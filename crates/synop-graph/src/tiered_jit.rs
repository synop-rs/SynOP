//! Phase J4: Symbolic Dynamic-Shape JIT (`SymbolicJitExecutor`), 4-Tier Tiered Compilation
//! (`TieredJitEngine`), Persistent AOT v3 Artifact Bundle (`SYNPAOT3`), and Static Ping-Pong
//! Control-Flow Loop Execution (`LoopedGraphRunner`).
//!
//! Connects `SymEngine` + `GuardKey7Layer` + `general_fusion_pass` + `CodegenRegistry` +
//! `CpuJitKernelCache` + `SynopModelContainer` into an end-to-end zero-crate tiered JIT runtime.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, DeviceKind, ExecutionContext, KernelArgs, KernelSpec, LaunchGrid};

use crate::alias_guard_aot::{PointsToAliasDb, SynopModelContainer};
use crate::codegen::{CodegenRegistry, CodegenTarget, EmittedKernelArtifact};
use crate::executor::GraphExecutor;
use crate::fusion::{FusedRegionIr, FusedRegionKind, FusionPolicy};
use crate::ir::{IrGraph, IrOp, ValueId};
use crate::passes::{MemoryPlan, MemoryPlanner, StorageLoc, optimize_graph_general};
use crate::sym_engine::{SymEngine, SymVarId};
use crate::x86_jit::CpuJitKernelCache;

// ============================================================================
// 1. Symbolic Dynamic-Shape Polymorphic JIT Executor (`SymbolicJitExecutor`)
// ============================================================================

/// Shape-polymorphic native CPU JIT executor backed by [`SymEngine`] guards and epoch/adapter
/// invalidation (`precision_epoch`, `adapter_tag`).
///
/// Compiles fused `Elementwise1D` / `Elementwise2D` / `RowRmsNormFused` kernels **ONCE** for a
/// fixed trailing hidden dimension `cols` and executes across **arbitrary dynamic leading
/// dimensions (`rows = B * S`) with ZERO recompilations** and high-water-mark buffer reuse!
pub struct SymbolicJitExecutor {
    ctx: Arc<ComputeContext>,
    graph: IrGraph,
    mem_plan: MemoryPlan,
    live_nodes: Vec<usize>,
    sym_engine: SymEngine,
    sym_rows_var: SymVarId,
    expected_cols: usize,
    precision_epoch: u64,
    adapter_tag: u64,
    /// Pre-compiled native `FMT_CPU_JIT_WX` kernels indexed by live node index.
    compiled_regions: HashMap<usize, Arc<Box<dyn CompiledKernel>>>,
    /// High-water-mark reusable slot buffers (`slot_capacity_rows` tracks allocated rows).
    slot_capacity_rows: usize,
    slot_buffers: Vec<DenseTensor>,
    cache_hits: u64,
    recompile_count: u64,
}

impl SymbolicJitExecutor {
    /// Compiles `raw_graph` with generalized DAG fusion and installs symbolic leading-dimension
    /// guards via `sym_engine` (`sym_rows_var`).
    pub fn compile(
        ctx: Arc<ComputeContext>,
        mut raw_graph: IrGraph,
        policy: FusionPolicy,
        sym_engine: SymEngine,
        sym_rows_var: SymVarId,
        expected_cols: usize,
        precision_epoch: u64,
        adapter_tag: u64,
    ) -> ComputeResult<Self> {
        if ctx.device_kind() != DeviceKind::CPU {
            return Err(ComputeError::InvalidArgument(
                "SymbolicJitExecutor currently targets CPU native W^X JIT",
            ));
        }
        optimize_graph_general(&mut raw_graph, policy);
        let mem_plan = MemoryPlanner::plan(&raw_graph);
        PointsToAliasDb::analyze(&raw_graph, &mem_plan)?.verify_hazard_free()?;

        let live_nodes: Vec<usize> = raw_graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.alive && !n.op.is_source())
            .map(|(i, _)| i)
            .collect();

        let mut compiled_regions = HashMap::new();
        for &nidx in &live_nodes {
            match &raw_graph.nodes[nidx].op {
                IrOp::FusedRegion { region } => {
                    if CpuJitKernelCache::host_supports_native_jit() {
                        let (k, _) = CpuJitKernelCache::global().get_or_compile(&ctx, region)?;
                        compiled_regions.insert(nidx, k);
                    }
                }
                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "SymbolicJitExecutor requires all live compute nodes to fuse into FusedRegion (use wrap_single_jittable=true for single ops)",
                    ));
                }
            }
        }

        Ok(Self {
            ctx,
            graph: raw_graph,
            mem_plan,
            live_nodes,
            sym_engine,
            sym_rows_var,
            expected_cols,
            precision_epoch,
            adapter_tag,
            compiled_regions,
            slot_capacity_rows: 0,
            slot_buffers: Vec::new(),
            cache_hits: 0,
            recompile_count: 1,
        })
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    pub fn recompile_count(&self) -> u64 {
        self.recompile_count
    }

    pub fn slot_capacity_rows(&self) -> usize {
        self.slot_capacity_rows
    }

    /// Invalidates & triggers a fresh guard-epoch stamp when precision quantization changes.
    pub fn update_precision_epoch(&mut self, new_epoch: u64) {
        if new_epoch != self.precision_epoch {
            self.precision_epoch = new_epoch;
            self.recompile_count += 1;
        }
    }

    /// Invalidates & updates the active LoRA/adapter tag.
    pub fn update_adapter_tag(&mut self, new_tag: u64) {
        if new_tag != self.adapter_tag {
            self.adapter_tag = new_tag;
            self.recompile_count += 1;
        }
    }

    /// Executes the compiled symbolic graph for ANY dynamic leading dimension `dyn_rows`
    /// satisfying `self.sym_engine` constraints — with **ZERO recompilations**!
    pub fn execute_dynamic(
        &mut self,
        inputs: &[DenseTensor],
        precision_epoch: u64,
        adapter_tag: u64,
    ) -> ComputeResult<Vec<DenseTensor>> {
        if inputs.len() != self.graph.inputs.len() {
            return Err(ComputeError::InvalidArgument(
                "SymbolicJitExecutor input arity mismatch",
            ));
        }
        if precision_epoch != self.precision_epoch || adapter_tag != self.adapter_tag {
            self.precision_epoch = precision_epoch;
            self.adapter_tag = adapter_tag;
            self.recompile_count += 1;
        } else {
            self.cache_hits += 1;
        }

        // Determine runtime `dyn_rows` from the first non-1D (or 2D+) input tensor!
        let mut dyn_rows_opt: Option<usize> = None;
        for (i, t) in inputs.iter().enumerate() {
            if t.dtype() != ScalarDType::F32 {
                return Err(ComputeError::InvalidArgument(
                    "SymbolicJitExecutor expects F32 inputs",
                ));
            }
            let r = t.rank();
            let orig_dims = &self.graph.values[self.graph.inputs[i].0 as usize].dims;
            if orig_dims.len() == 1 && orig_dims[0] as usize == self.expected_cols {
                // 1D broadcast vector `[cols]` (e.g. rmsnorm weight or bias)
                if r != 1 || t.dims()[0] != self.expected_cols {
                    return Err(ComputeError::InvalidArgument(
                        "SymbolicJitExecutor 1D broadcast input length mismatch",
                    ));
                }
            } else {
                if r == 0 || t.dims()[r - 1] != self.expected_cols {
                    return Err(ComputeError::InvalidArgument(
                        "SymbolicJitExecutor trailing cols guard violated",
                    ));
                }
                let rows = t.numel() / self.expected_cols;
                if let Some(prev) = dyn_rows_opt {
                    if prev != rows {
                        return Err(ComputeError::InvalidArgument(
                            "SymbolicJitExecutor mismatched dynamic rows across inputs",
                        ));
                    }
                } else {
                    dyn_rows_opt = Some(rows);
                }
            }
        }
        let dyn_rows = dyn_rows_opt.ok_or(ComputeError::InvalidArgument(
            "SymbolicJitExecutor found no dynamic-row tensor input",
        ))?;

        // Evaluate `SymEngine` algebraic constraints on runtime `dyn_rows`!
        let mut bindings = BTreeMap::new();
        bindings.insert(self.sym_rows_var, dyn_rows as i64);
        if !self.sym_engine.verify_guards(&bindings)? {
            return Err(ComputeError::InvalidArgument(
                "SymbolicJitExecutor SymEngine dynamic shape guard failed",
            ));
        }

        // High-water-mark static slot pool: grow only when `dyn_rows > slot_capacity_rows`.
        if dyn_rows > self.slot_capacity_rows && !self.mem_plan.slots.is_empty() {
            self.slot_buffers.clear();
            let cap_elems = (dyn_rows * self.expected_cols) as i64;
            for _ in &self.mem_plan.slots {
                self.slot_buffers
                    .push(DenseTensor::allocate(&self.ctx, &[cap_elems], ScalarDType::F32)?);
            }
            self.slot_capacity_rows = dyn_rows;
        }

        // Allocate output tensors at the exact runtime shape `[dyn_rows, expected_cols]`.
        let mut outputs = Vec::with_capacity(self.graph.outputs.len());
        for _ in &self.graph.outputs {
            outputs.push(DenseTensor::allocate(
                &self.ctx,
                &[dyn_rows as i64, self.expected_cols as i64],
                ScalarDType::F32,
            )?);
        }

        let resolve = |vid: ValueId| -> ComputeResult<&DenseTensor> {
            match self.mem_plan.locations[vid.0 as usize] {
                StorageLoc::Input(i) => Ok(&inputs[i]),
                StorageLoc::Param(p) => Ok(&self.graph.params[p]),
                StorageLoc::Output(o) => Ok(&outputs[o]),
                StorageLoc::Slot(s) => Ok(&self.slot_buffers[s]),
                StorageLoc::Unused => {
                    Err(ComputeError::InvalidArgument("referenced unused SSA value"))
                }
            }
        };

        for &nidx in &self.live_nodes {
            let node = &self.graph.nodes[nidx];
            let IrOp::FusedRegion { ref region } = node.op else {
                unreachable!()
            };
            let mut in_tensors = Vec::with_capacity(region.external_inputs.len());
            for &vid in &region.external_inputs {
                in_tensors.push(resolve(vid)?);
            }
            let mut out_tensors = Vec::with_capacity(node.outputs.len());
            for &vid in &node.outputs {
                out_tensors.push(resolve(vid)?);
            }

            if let Some(kernel) = self.compiled_regions.get(&nidx) {
                let mut bufs: Vec<&dyn DeviceBuffer> =
                    Vec::with_capacity(in_tensors.len() + out_tensors.len());
                for t in &in_tensors {
                    bufs.push(t.buffer());
                }
                for t in &out_tensors {
                    bufs.push(t.buffer());
                }
                let (total_work, grain) = match region.kind {
                    FusedRegionKind::Elementwise1D { .. } => {
                        (dyn_rows * self.expected_cols, 4096usize)
                    }
                    FusedRegionKind::Elementwise2D { cols, .. }
                    | FusedRegionKind::RowRmsNormFused { cols, .. } => {
                        (dyn_rows, (4096usize / cols.max(1)).max(1))
                    }
                };
                let grid_x = if total_work >= grain * 2 {
                    total_work.div_ceil(grain).max(1) as u32
                } else {
                    1
                };
                let grid = LaunchGrid::new_1d(grid_x, grain as u32);
                let args = KernelArgs::new(grid, &bufs, &[]).with_total_elems(total_work);
                self.ctx.device().launch(
                    self.ctx.stream().as_ref(),
                    kernel.as_ref().as_ref(),
                    &args,
                    &ExecutionContext::default(),
                )?;
            } else {
                // Portable fallback with dynamically updated region dimensions.
                let mut dyn_region: FusedRegionIr = (**region).clone();
                dyn_region.kind = match dyn_region.kind {
                    FusedRegionKind::Elementwise1D { .. } => FusedRegionKind::Elementwise1D {
                        total_elems: dyn_rows * self.expected_cols,
                    },
                    FusedRegionKind::Elementwise2D { cols, .. } => {
                        FusedRegionKind::Elementwise2D {
                            rows: dyn_rows,
                            cols,
                        }
                    }
                    FusedRegionKind::RowRmsNormFused { cols, .. } => {
                        FusedRegionKind::RowRmsNormFused {
                            rows: dyn_rows,
                            cols,
                        }
                    }
                };
                dyn_region.eval_cpu_tensors(&in_tensors, &out_tensors)?;
            }
        }

        Ok(outputs)
    }
}

// ============================================================================
// 2. 4-Tier Tiered Compilation Engine (`TieredJitEngine`, `JitTier`)
//    + Persistent AOT v3 Artifact Container (`SYNPAOT3`)
// ============================================================================

/// Compilation tier inside [`TieredJitEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum JitTier {
    /// Immediate eager execution (`0 ms` compile warmup).
    Tier0Eager = 0,
    /// Generalized DAG fusion + native `x86_64` AVX2+FMA W^X JIT.
    Tier1FusedJit = 1,
    /// Multi-target codegen artifacts materialized & ready for persistent cache export.
    Tier2SpecializedCached = 2,
    /// Loaded directly from frozen `SYNPAOT3` binary bundle with pre-compiled W^X kernels.
    Tier3AotFrozen = 3,
}

const AOT3_MAGIC: &[u8; 8] = b"SYNPAOT3";

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// 4-Tier adaptive JIT runtime (`Tier 0 -> Tier 1 -> Tier 2 -> Tier 3 AOT Frozen`).
pub struct TieredJitEngine {
    ctx: Arc<ComputeContext>,
    raw_graph: IrGraph,
    policy: FusionPolicy,
    tier1_threshold: u64,
    tier2_threshold: u64,
    call_count: u64,
    tier: JitTier,
    eager_exec: Option<GraphExecutor>,
    jit_exec: Option<GraphExecutor>,
    artifacts: Vec<EmittedKernelArtifact>,
    export_targets: Vec<CodegenTarget>,
}

impl TieredJitEngine {
    pub fn new(
        ctx: Arc<ComputeContext>,
        raw_graph: IrGraph,
        policy: FusionPolicy,
        tier1_threshold: u64,
        tier2_threshold: u64,
    ) -> ComputeResult<Self> {
        let eager = GraphExecutor::compile(Arc::clone(&ctx), raw_graph.clone(), false)?;
        Ok(Self {
            ctx,
            raw_graph,
            policy,
            tier1_threshold: tier1_threshold.max(1),
            tier2_threshold: tier2_threshold.max(tier1_threshold.max(1)),
            call_count: 0,
            tier: JitTier::Tier0Eager,
            eager_exec: Some(eager),
            jit_exec: None,
            artifacts: Vec::new(),
            export_targets: vec![
                CodegenTarget::X86_64Avx2Wx,
                CodegenTarget::CudaC { sm_arch: 89 },
                CodegenTarget::MetalMsl,
                CodegenTarget::WebGpuWgsl,
                CodegenTarget::PortableC99,
            ],
        })
    }

    pub fn with_export_targets(mut self, targets: Vec<CodegenTarget>) -> Self {
        self.export_targets = targets;
        self
    }

    pub fn current_tier(&self) -> JitTier {
        self.tier
    }

    pub fn call_count(&self) -> u64 {
        self.call_count
    }

    pub fn artifacts(&self) -> &[EmittedKernelArtifact] {
        &self.artifacts
    }

    /// Runs one step, automatically promoting `Tier0 -> Tier1 -> Tier2` according to call count.
    pub fn run_f32(&mut self, inputs: &[&[f32]]) -> ComputeResult<Vec<Vec<f32>>> {
        self.call_count += 1;

        if self.tier == JitTier::Tier0Eager && self.call_count >= self.tier1_threshold {
            let jit = GraphExecutor::compile_jit(
                Arc::clone(&self.ctx),
                self.raw_graph.clone(),
                self.policy,
            )?;
            self.jit_exec = Some(jit);
            self.tier = JitTier::Tier1FusedJit;
        }

        if self.tier == JitTier::Tier1FusedJit && self.call_count >= self.tier2_threshold {
            self.materialize_tier2_artifacts()?;
            self.tier = JitTier::Tier2SpecializedCached;
        }

        let exec = match self.tier {
            JitTier::Tier0Eager => self
                .eager_exec
                .as_ref()
                .ok_or(ComputeError::InvalidArgument("Tier0 eager executor not initialized"))?,
            JitTier::Tier1FusedJit | JitTier::Tier2SpecializedCached | JitTier::Tier3AotFrozen => {
                self.jit_exec
                    .as_ref()
                    .ok_or(ComputeError::InvalidArgument("JIT executor not initialized"))?
            }
        };
        for (i, slice) in inputs.iter().enumerate() {
            exec.set_input_f32(i, slice)?;
        }
        exec.execute()?;
        let n_outs = exec.graph().outputs.len();
        let mut outs = Vec::with_capacity(n_outs);
        for o in 0..n_outs {
            outs.push(exec.read_output_f32(o)?);
        }
        Ok(outs)
    }

    fn materialize_tier2_artifacts(&mut self) -> ComputeResult<()> {
        let Some(ref exec) = self.jit_exec else {
            return Ok(());
        };
        let mut seen = HashMap::<(u64, u8), ()>::new();
        self.artifacts.clear();
        for node in &exec.graph().nodes {
            if !node.alive {
                continue;
            }
            if let IrOp::FusedRegion { ref region } = node.op {
                let fp = region.structural_fingerprint();
                for &tgt in &self.export_targets {
                    if seen.insert((fp, tgt.tag_u8()), ()).is_some() {
                        continue;
                    }
                    if let Ok(art) = CodegenRegistry::global().emit(region, tgt, None) {
                        self.artifacts.push(art);
                    }
                }
            }
        }
        Ok(())
    }

    /// Exports a frozen self-verifying **`SYNPAOT3`** binary bundle containing:
    /// 1. Optimized `IrGraph` + embedded weights (`SynopModelContainer` blob)
    /// 2. Pre-compiled multi-target kernel artifacts (including raw `x86_64` W^X machine code!)
    /// 3. Trailing 64-bit FNV-1a integrity checksum.
    pub fn freeze_to_aot_v3_bytes(&mut self) -> ComputeResult<Vec<u8>> {
        if self.jit_exec.is_none() {
            self.jit_exec = Some(GraphExecutor::compile_jit(
                Arc::clone(&self.ctx),
                self.raw_graph.clone(),
                self.policy,
            )?);
        }
        if self.artifacts.is_empty() {
            self.materialize_tier2_artifacts()?;
        }
        self.tier = JitTier::Tier3AotFrozen;

        let jit_exec = self.jit_exec.as_ref().ok_or(ComputeError::InvalidArgument(
            "JIT executor not initialized for AOT v3 freeze",
        ))?;
        let graph_blob = SynopModelContainer::save_bytes(jit_exec.graph(), &self.ctx)?;
        let mut out = Vec::with_capacity(graph_blob.len() + 4096);
        out.extend_from_slice(AOT3_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes()); // format version 3
        out.extend_from_slice(&(graph_blob.len() as u64).to_le_bytes());
        out.extend_from_slice(&graph_blob);

        out.extend_from_slice(&(self.artifacts.len() as u32).to_le_bytes());
        for art in &self.artifacts {
            out.push(art.target.tag_u8());
            let sm = match art.target {
                CodegenTarget::CudaC { sm_arch } | CodegenTarget::CudaPtx { sm_arch } => sm_arch,
                _ => 0,
            };
            out.extend_from_slice(&sm.to_le_bytes());
            out.extend_from_slice(&art.fingerprint.to_le_bytes());
            out.push(art.hal_format_tag);
            out.extend_from_slice(&(art.entry_point.len() as u32).to_le_bytes());
            out.extend_from_slice(art.entry_point.as_bytes());
            out.extend_from_slice(&(art.payload.len() as u64).to_le_bytes());
            out.extend_from_slice(&art.payload);
        }

        let checksum = fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// Loads a frozen `SYNPAOT3` bundle directly at [`JitTier::Tier3AotFrozen`], verifying the
    /// integrity checksum and verifying pre-compiled `FMT_CPU_JIT_WX` machine code directly via
    /// L0 `CpuDevice::compile_kernel`!
    pub fn load_frozen_aot_v3(ctx: Arc<ComputeContext>, bytes: &[u8]) -> ComputeResult<Self> {
        if bytes.len() < 28 {
            return Err(ComputeError::InvalidArgument("SYNPAOT3 bundle too small"));
        }
        let read_u8_at = |buf: &[u8], pos: &mut usize| -> ComputeResult<u8> {
            let b = *buf
                .get(*pos)
                .ok_or(ComputeError::InvalidArgument("SYNPAOT3 bundle truncated reading u8"))?;
            *pos += 1;
            Ok(b)
        };
        let read_u32_at = |buf: &[u8], pos: &mut usize| -> ComputeResult<u32> {
            let arr: [u8; 4] = buf
                .get(*pos..*pos + 4)
                .and_then(|s| s.try_into().ok())
                .ok_or(ComputeError::InvalidArgument("SYNPAOT3 bundle truncated reading u32"))?;
            *pos += 4;
            Ok(u32::from_le_bytes(arr))
        };
        let read_u64_at = |buf: &[u8], pos: &mut usize| -> ComputeResult<u64> {
            let arr: [u8; 8] = buf
                .get(*pos..*pos + 8)
                .and_then(|s| s.try_into().ok())
                .ok_or(ComputeError::InvalidArgument("SYNPAOT3 bundle truncated reading u64"))?;
            *pos += 8;
            Ok(u64::from_le_bytes(arr))
        };

        let payload = &bytes[..bytes.len() - 8];
        let expected_sum_bytes: [u8; 8] = bytes
            .get(bytes.len() - 8..)
            .and_then(|s| s.try_into().ok())
            .ok_or(ComputeError::InvalidArgument("SYNPAOT3 checksum truncated"))?;
        let expected_sum = u64::from_le_bytes(expected_sum_bytes);
        if fnv1a_64(payload) != expected_sum {
            return Err(ComputeError::InvalidArgument("SYNPAOT3 checksum mismatch"));
        }
        if &payload[0..8] != AOT3_MAGIC {
            return Err(ComputeError::InvalidArgument("SYNPAOT3 invalid magic"));
        }
        let mut hdr_pos = 8usize;
        let ver = read_u32_at(payload, &mut hdr_pos)?;
        if ver != 3 {
            return Err(ComputeError::InvalidArgument("SYNPAOT3 unsupported version"));
        }
        let g_len = read_u64_at(payload, &mut hdr_pos)? as usize;
        if 20usize.saturating_add(g_len).saturating_add(4) > payload.len() {
            return Err(ComputeError::InvalidArgument("SYNPAOT3 graph blob truncated"));
        }
        let graph = SynopModelContainer::load_bytes(&payload[20..20 + g_len], &ctx)?;

        let mut pos = 20 + g_len;
        let n_art = read_u32_at(payload, &mut pos)? as usize;
        let mut artifacts = Vec::with_capacity(n_art);
        for _ in 0..n_art {
            let tag = read_u8_at(payload, &mut pos)?;
            let sm = read_u32_at(payload, &mut pos)?;
            let fp = read_u64_at(payload, &mut pos)?;
            let hal_fmt = read_u8_at(payload, &mut pos)?;
            let ep_len = read_u32_at(payload, &mut pos)? as usize;
            let ep_slice = payload
                .get(pos..pos.saturating_add(ep_len))
                .ok_or(ComputeError::InvalidArgument("SYNPAOT3 entry_point truncated"))?;
            let entry_point = core::str::from_utf8(ep_slice)
                .map_err(|_| ComputeError::InvalidArgument("SYNPAOT3 invalid entry_point UTF-8"))?
                .to_owned();
            pos += ep_len;
            let p_len = read_u64_at(payload, &mut pos)? as usize;
            let art_payload = payload
                .get(pos..pos.saturating_add(p_len))
                .ok_or(ComputeError::InvalidArgument("SYNPAOT3 artifact payload truncated"))?
                .to_vec();
            pos += p_len;

            let target = match tag {
                0 => CodegenTarget::X86_64Avx2Wx,
                1 => CodegenTarget::CudaC { sm_arch: sm },
                2 => CodegenTarget::CudaPtx { sm_arch: sm },
                3 => CodegenTarget::RocmHip,
                4 => CodegenTarget::MetalMsl,
                5 => CodegenTarget::WebGpuWgsl,
                6 => CodegenTarget::VulkanSpirv,
                7 => CodegenTarget::PortableC99,
                _ => return Err(ComputeError::InvalidArgument("SYNPAOT3 unknown target tag")),
            };

            // Validate pre-compiled W^X binary loads cleanly into L0 CpuDevice right away!
            if target == CodegenTarget::X86_64Avx2Wx
                && ctx.device_kind() == DeviceKind::CPU
                && CpuJitKernelCache::host_supports_native_jit()
            {
                let spec = KernelSpec::new(
                    &entry_point,
                    &entry_point,
                    DeviceKind::CPU,
                    KernelSpec::FMT_CPU_JIT_WX,
                    &art_payload,
                );
                let _compiled = ctx.device().compile_kernel(&spec)?;
            }

            artifacts.push(EmittedKernelArtifact {
                target,
                entry_point,
                fingerprint: fp,
                hal_format_tag: hal_fmt,
                schedule: crate::codegen::TileScheduleSpec::auto_select(
                    target,
                    None,
                    &FusedRegionKind::Elementwise1D { total_elems: 1 },
                ),
                payload: art_payload,
            });
        }

        // Compile graph executor directly with already-fused `IrOp::FusedRegion` nodes!
        let jit_exec = GraphExecutor::compile_jit(
            Arc::clone(&ctx),
            graph.clone(),
            FusionPolicy::default(),
        )?;
        Ok(Self {
            ctx,
            raw_graph: graph,
            policy: FusionPolicy::default(),
            tier1_threshold: 1,
            tier2_threshold: 1,
            call_count: 0,
            tier: JitTier::Tier3AotFrozen,
            eager_exec: None,
            jit_exec: Some(jit_exec),
            artifacts,
            export_targets: Vec::new(),
        })
    }
}

// ============================================================================
// 3. Control-Flow Loop Execution (`LoopedGraphRunner` for Ouro / DLM / Diffusion)
// ============================================================================

/// Outcome of a fixed-point / iterative [`LoopedGraphRunner`] execution.
#[derive(Clone, Debug)]
pub struct LoopExecutionReport {
    pub steps_executed: usize,
    pub converged: bool,
    pub final_max_delta: f32,
    pub final_state: Vec<f32>,
}

/// Executes a compiled JIT body graph iteratively (`h_{k+1} = Body(h_k, static_inputs...)`)
/// with static buffer reuse and optional fixed-point convergence early-exit (`Ouro` Looped
/// Transformer, DLM iterative refinement, or Diffusion Euler steps).
pub struct LoopedGraphRunner {
    body: GraphExecutor,
    state_input_slot: usize,
    state_output_slot: usize,
}

impl LoopedGraphRunner {
    pub fn new(body: GraphExecutor, state_input_slot: usize, state_output_slot: usize) -> Self {
        Self {
            body,
            state_input_slot,
            state_output_slot,
        }
    }

    pub fn body(&self) -> &GraphExecutor {
        &self.body
    }

    /// Runs up to `max_steps` iterations feeding output `state_output_slot` back into input
    /// `state_input_slot`, stopping early when `max_i |h_{k+1}[i] - h_k[i]| < convergence_tol`.
    pub fn run_loop(
        &self,
        initial_state: &[f32],
        static_inputs: &[(usize, &[f32])],
        max_steps: usize,
        convergence_tol: Option<f32>,
    ) -> ComputeResult<LoopExecutionReport> {
        for &(slot, data) in static_inputs {
            self.body.set_input_f32(slot, data)?;
        }
        let mut cur = initial_state.to_vec();
        let mut steps_executed = 0usize;
        let mut converged = false;
        let mut final_max_delta = f32::INFINITY;

        for _ in 0..max_steps {
            self.body.set_input_f32(self.state_input_slot, &cur)?;
            self.body.execute()?;
            let next = self.body.read_output_f32(self.state_output_slot)?;
            steps_executed += 1;

            let max_delta = cur
                .iter()
                .zip(next.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            final_max_delta = max_delta;
            cur = next;

            if let Some(tol) = convergence_tol {
                if max_delta < tol {
                    converged = true;
                    break;
                }
            }
        }

        Ok(LoopExecutionReport {
            steps_executed,
            converged,
            final_max_delta,
            final_state: cur,
        })
    }
}
