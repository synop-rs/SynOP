//! Compiler Optimization Passes & Static Liveness Memory Planner:
//! - [`dce_pass`]: Dead Code Elimination (reverse reachability from graph outputs)
//! - [`cse_pass`]: Common Subexpression Elimination (commutative canonicalization)
//! - [`fusion_pass`]: Pattern Rewrites (`Add + RmsNorm -> FusedAddRmsNorm`, `AddBias + Act -> FusedBiasAct`)
//! - [`MemoryPlanner`]: Live-interval greedy best-fit static buffer slot reuse

use std::collections::{HashMap, HashSet};

use synop_compute::ActivationOp;
use synop_dtype::ScalarDType;

use crate::fusion::{FusionPolicy, GeneralFusionReport, general_fusion_pass};
use crate::ir::{IrGraph, IrOp, NodeId, ValueId};

/// Summary metrics produced by running the optimization pipeline on an [`IrGraph`].
#[derive(Clone, Debug, Default)]
pub struct PassReport {
    pub orig_live_ops: usize,
    pub dce_removed: usize,
    pub cse_deduped: usize,
    pub fused_add_rmsnorm: usize,
    pub fused_bias_act: usize,
    pub general_fusion: GeneralFusionReport,
    pub opt_live_ops: usize,
}

/// Runs the canonical optimization pipeline: `DCE -> CSE -> Fusion -> DCE`.
pub fn optimize_graph(graph: &mut IrGraph) -> PassReport {
    let orig_live_ops = graph.live_compute_ops();
    let dce1 = dce_pass(graph);
    let cse = cse_pass(graph);
    let (f_add_rms, f_bias_act) = fusion_pass(graph);
    let dce2 = dce_pass(graph);
    let opt_live_ops = graph.live_compute_ops();
    PassReport {
        orig_live_ops,
        dce_removed: dce1 + dce2,
        cse_deduped: cse,
        fused_add_rmsnorm: f_add_rms,
        fused_bias_act: f_bias_act,
        general_fusion: GeneralFusionReport::default(),
        opt_live_ops,
    }
}

/// Runs the Phase J1 generalized optimization pipeline:
/// `DCE -> CSE -> General DAG Subgraph Fusion -> DCE`.
pub fn optimize_graph_general(graph: &mut IrGraph, policy: FusionPolicy) -> PassReport {
    let orig_live_ops = graph.live_compute_ops();
    let dce1 = dce_pass(graph);
    let cse = cse_pass(graph);
    let general_fusion = general_fusion_pass(graph, policy);
    let dce2 = dce_pass(graph);
    let opt_live_ops = graph.live_compute_ops();
    PassReport {
        orig_live_ops,
        dce_removed: dce1 + dce2,
        cse_deduped: cse,
        fused_add_rmsnorm: 0,
        fused_bias_act: 0,
        general_fusion,
        opt_live_ops,
    }
}

/// Dead Code Elimination: marks unreachable compute nodes dead via reverse DFS from `graph.outputs`.
pub fn dce_pass(graph: &mut IrGraph) -> usize {
    let mut reachable = vec![false; graph.nodes.len()];
    let mut stack: Vec<NodeId> = Vec::new();
    for &out_v in &graph.outputs {
        if let Some(prod) = graph.values[out_v.0 as usize].producer {
            stack.push(prod);
        }
    }
    while let Some(nid) = stack.pop() {
        let idx = nid.0 as usize;
        if reachable[idx] || !graph.nodes[idx].alive {
            continue;
        }
        reachable[idx] = true;
        for inp in graph.nodes[idx].op.inputs() {
            if let Some(prod) = graph.values[inp.0 as usize].producer {
                stack.push(prod);
            }
        }
    }
    let mut removed = 0usize;
    for (idx, node) in graph.nodes.iter_mut().enumerate() {
        if node.alive && !node.op.is_source() && !reachable[idx] {
            node.alive = false;
            removed += 1;
        }
    }
    removed
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CseKey {
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    Scale(ValueId, u32),
    Activation(ValueId, u32, u32, u32),
    ActivationBwd(ValueId, ValueId, u32, u32, u32),
    RmsNorm(ValueId, ValueId, u32),
    RmsNormBwd(ValueId, ValueId, ValueId, u32),
    MatMul(ValueId, ValueId, bool, bool),
    AddBias(ValueId, ValueId, usize),
    BiasBwd(ValueId, usize, usize),
    SwiGlu(ValueId, ValueId),
    SwiGluBwd(ValueId, ValueId, ValueId),
    MseLossGrad(ValueId, ValueId),
    CrossEntropyLossGrad(ValueId, ValueId),
    Embedding(ValueId, ValueId),
    EmbeddingBwd(ValueId, ValueId, usize),
    Rope(ValueId, usize, usize, u32),
    RopeBwd(ValueId, usize, usize, u32),
    CausalSdpa(ValueId, ValueId, ValueId, usize, usize),
    CausalSdpaBwd(ValueId, ValueId, ValueId, ValueId, ValueId, usize, usize),
    FusedAddRmsNorm(ValueId, ValueId, ValueId, u32),
    FusedBiasAct(ValueId, ValueId, usize, u32, u32, u32),
    Div(ValueId, ValueId),
    AddConst(ValueId, u32),
    MulAdd(ValueId, ValueId, ValueId),
    Neg(ValueId),
    Abs(ValueId),
    Sqrt(ValueId),
    Rsqrt(ValueId, u32),
    Exp(ValueId),
    Softcap(ValueId, u32),
    Clamp(ValueId, u32, u32),
    GatedResidualMix(ValueId, ValueId, ValueId),
}

fn act_key(op: ActivationOp) -> (u32, u32, u32) {
    let (t, p1, p2) = op.tag_and_params();
    (t, p1.to_bits(), p2.to_bits())
}

fn op_to_cse_key(op: &IrOp) -> Option<CseKey> {
    match op {
        IrOp::Input { .. } | IrOp::Param { .. } | IrOp::FusedRegion { .. } => None,
        IrOp::Add { a, b } => Some(CseKey::Add((*a).min(*b), (*a).max(*b))),
        IrOp::Sub { a, b } => Some(CseKey::Sub(*a, *b)),
        IrOp::Mul { a, b } => Some(CseKey::Mul((*a).min(*b), (*a).max(*b))),
        IrOp::Div { a, b } => Some(CseKey::Div(*a, *b)),
        IrOp::Scale { x, factor_bits } => Some(CseKey::Scale(*x, *factor_bits)),
        IrOp::AddConst { x, val_bits } => Some(CseKey::AddConst(*x, *val_bits)),
        IrOp::MulAdd { a, b, c } => Some(CseKey::MulAdd((*a).min(*b), (*a).max(*b), *c)),
        IrOp::Neg { x } => Some(CseKey::Neg(*x)),
        IrOp::Abs { x } => Some(CseKey::Abs(*x)),
        IrOp::Sqrt { x } => Some(CseKey::Sqrt(*x)),
        IrOp::Rsqrt { x, eps_bits } => Some(CseKey::Rsqrt(*x, *eps_bits)),
        IrOp::Exp { x } => Some(CseKey::Exp(*x)),
        IrOp::Softcap { x, cap_bits } => Some(CseKey::Softcap(*x, *cap_bits)),
        IrOp::Clamp { x, min_bits, max_bits } => Some(CseKey::Clamp(*x, *min_bits, *max_bits)),
        IrOp::GatedResidualMix { h, f_x, gate_raw } => {
            Some(CseKey::GatedResidualMix(*h, *f_x, *gate_raw))
        }
        IrOp::Activation { x, op } => {
            let (t, p1, p2) = act_key(*op);
            Some(CseKey::Activation(*x, t, p1, p2))
        }
        IrOp::ActivationBwd { dy, x, op } => {
            let (t, p1, p2) = act_key(*op);
            Some(CseKey::ActivationBwd(*dy, *x, t, p1, p2))
        }
        IrOp::RmsNorm { x, w, eps_bits } => Some(CseKey::RmsNorm(*x, *w, *eps_bits)),
        IrOp::RmsNormBwd { dy, x, w, eps_bits } => Some(CseKey::RmsNormBwd(*dy, *x, *w, *eps_bits)),
        IrOp::MatMul {
            a,
            b,
            transpose_a,
            transpose_b,
        } => Some(CseKey::MatMul(*a, *b, *transpose_a, *transpose_b)),
        IrOp::AddBias { x, bias, axis } => Some(CseKey::AddBias(*x, *bias, *axis)),
        IrOp::BiasBwd { dy, axis, dim } => Some(CseKey::BiasBwd(*dy, *axis, *dim)),
        IrOp::SwiGlu { gate, up } => Some(CseKey::SwiGlu(*gate, *up)),
        IrOp::SwiGluBwd { dy, gate, up } => Some(CseKey::SwiGluBwd(*dy, *gate, *up)),
        IrOp::MseLossGrad { pred, target } => Some(CseKey::MseLossGrad(*pred, *target)),
        IrOp::CrossEntropyLossGrad { logits, targets } => {
            Some(CseKey::CrossEntropyLossGrad(*logits, *targets))
        }
        IrOp::Embedding { table, ids } => Some(CseKey::Embedding(*table, *ids)),
        IrOp::EmbeddingBwd { dy, ids, vocab } => Some(CseKey::EmbeddingBwd(*dy, *ids, *vocab)),
        IrOp::Rope { x, num_heads, head_dim, theta_bits } => {
            Some(CseKey::Rope(*x, *num_heads, *head_dim, *theta_bits))
        }
        IrOp::RopeBwd { dy, num_heads, head_dim, theta_bits } => {
            Some(CseKey::RopeBwd(*dy, *num_heads, *head_dim, *theta_bits))
        }
        IrOp::CausalSdpa { q, k, v, num_heads, head_dim } => {
            Some(CseKey::CausalSdpa(*q, *k, *v, *num_heads, *head_dim))
        }
        IrOp::CausalSdpaBwd { dy, q, k, v, o, num_heads, head_dim } => {
            Some(CseKey::CausalSdpaBwd(*dy, *q, *k, *v, *o, *num_heads, *head_dim))
        }
        IrOp::FusedAddRmsNorm { a, b, w, eps_bits } => {
            Some(CseKey::FusedAddRmsNorm((*a).min(*b), (*a).max(*b), *w, *eps_bits))
        }
        IrOp::FusedBiasAct { x, bias, axis, op } => {
            let (t, p1, p2) = act_key(*op);
            Some(CseKey::FusedBiasAct(*x, *bias, *axis, t, p1, p2))
        }
    }
}

/// Common Subexpression Elimination (CSE) with commutative canonicalization on `Add`/`Mul`,
/// strictly scoped by `remat_epoch` so rematerialized checkpoint segments are never merged back
/// into original forward activations.
pub fn cse_pass(graph: &mut IrGraph) -> usize {
    let mut remap: Vec<ValueId> = (0..graph.values.len()).map(|i| ValueId(i as u32)).collect();
    let mut seen: HashMap<(u32, CseKey), Vec<ValueId>> = HashMap::new();
    let mut deduped = 0usize;

    for node in &mut graph.nodes {
        if !node.alive {
            continue;
        }
        node.op.remap_inputs(&remap);
        let Some(key) = op_to_cse_key(&node.op) else {
            continue;
        };
        let scoped_key = (node.remat_epoch, key);
        if let Some(prev_outs) = seen.get(&scoped_key) {
            if prev_outs.len() == node.outputs.len() {
                for (&cur, &prev) in node.outputs.iter().zip(prev_outs.iter()) {
                    remap[cur.0 as usize] = prev;
                }
                node.alive = false;
                deduped += 1;
                continue;
            }
        }
        seen.insert(scoped_key, node.outputs.clone());
    }

    for out_v in &mut graph.outputs {
        *out_v = remap[out_v.0 as usize];
    }
    deduped
}

/// Pattern-matching Fusion Pass:
/// 1. `Add(a, b) -> RmsNorm(add_out, w, eps)` => multi-output `FusedAddRmsNorm(a, b, w, eps) -> (residual, normed)`
///    (preserves residual skip connections that also consume `add_out`!).
/// 2. `AddBias(x, bias, axis) -> Activation(bias_out, op)` (single-use) => `FusedBiasAct(x, bias, axis, op)`.
pub fn fusion_pass(graph: &mut IrGraph) -> (usize, usize) {
    let mut fused_add_rms = 0usize;
    let mut fused_bias_act = 0usize;

    // Build output-pinned set and per-value consumer lists.
    let output_set: HashSet<ValueId> = graph.outputs.iter().copied().collect();
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); graph.values.len()];
    for (nidx, node) in graph.nodes.iter().enumerate() {
        if !node.alive {
            continue;
        }
        for inp in node.op.inputs() {
            consumers[inp.0 as usize].push(nidx);
        }
    }

    // Pass 1: Fuse `Add -> RmsNorm` into multi-output `FusedAddRmsNorm`
    for rms_idx in 0..graph.nodes.len() {
        if !graph.nodes[rms_idx].alive {
            continue;
        }
        let IrOp::RmsNorm { x: add_val, w, eps_bits } = graph.nodes[rms_idx].op else {
            continue;
        };
        let Some(add_nid) = graph.values[add_val.0 as usize].producer else {
            continue;
        };
        let add_idx = add_nid.0 as usize;
        if !graph.nodes[add_idx].alive
            || graph.nodes[add_idx].remat_epoch != graph.nodes[rms_idx].remat_epoch
        {
            continue;
        }
        let IrOp::Add { a, b } = graph.nodes[add_idx].op else {
            continue;
        };
        let rms_val = graph.nodes[rms_idx].outputs[0];

        // Check topological soundness:
        // Case A: `w` is produced before `add_idx` -> fuse in-place at `add_idx`.
        let w_prod = graph.values[w.0 as usize].producer.map(|p| p.0 as usize);
        let can_place_at_add = w_prod.map(|p| p < add_idx).unwrap_or(true);
        if can_place_at_add {
            graph.nodes[add_idx].op = IrOp::FusedAddRmsNorm { a, b, w, eps_bits };
            graph.nodes[add_idx].outputs = vec![add_val, rms_val];
            graph.values[rms_val.0 as usize].producer = Some(NodeId(add_idx as u32));
            graph.nodes[rms_idx].alive = false;
            fused_add_rms += 1;
            continue;
        }

        // Case B: all consumers of `add_val` are at `>= rms_idx` -> fuse in-place at `rms_idx`.
        let all_after = consumers[add_val.0 as usize].iter().all(|&c| c >= rms_idx);
        if all_after {
            graph.nodes[rms_idx].op = IrOp::FusedAddRmsNorm { a, b, w, eps_bits };
            graph.nodes[rms_idx].outputs = vec![add_val, rms_val];
            graph.values[add_val.0 as usize].producer = Some(NodeId(rms_idx as u32));
            graph.nodes[add_idx].alive = false;
            fused_add_rms += 1;
        }
    }

    // Recompute consumer counts after Pass 1 before Pass 2.
    let mut use_count = vec![0usize; graph.values.len()];
    for node in &graph.nodes {
        if !node.alive {
            continue;
        }
        for inp in node.op.inputs() {
            use_count[inp.0 as usize] += 1;
        }
    }

    // Pass 2: Fuse single-use `AddBias -> Activation` into `FusedBiasAct`
    for act_idx in 0..graph.nodes.len() {
        if !graph.nodes[act_idx].alive {
            continue;
        }
        let IrOp::Activation { x: bias_val, op } = graph.nodes[act_idx].op else {
            continue;
        };
        if output_set.contains(&bias_val) || use_count[bias_val.0 as usize] != 1 {
            continue;
        }
        let Some(bias_nid) = graph.values[bias_val.0 as usize].producer else {
            continue;
        };
        let bias_idx = bias_nid.0 as usize;
        if !graph.nodes[bias_idx].alive
            || graph.nodes[bias_idx].remat_epoch != graph.nodes[act_idx].remat_epoch
        {
            continue;
        }
        let IrOp::AddBias { x, bias, axis } = graph.nodes[bias_idx].op else {
            continue;
        };
        graph.nodes[act_idx].op = IrOp::FusedBiasAct { x, bias, axis, op };
        graph.nodes[bias_idx].alive = false;
        fused_bias_act += 1;
    }

    (fused_add_rms, fused_bias_act)
}

// ============================================================================
// Static Liveness Memory Planner (Linear-Scan Best-Fit Slot Reuse)
// ============================================================================

/// Where each SSA [`ValueId`] lives at runtime inside a compiled `GraphExecutor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageLoc {
    Input(usize),
    Param(usize),
    Output(usize),
    Slot(usize),
    Unused,
}

/// Specification of a single statically pre-allocated reusable intermediate slot.
#[derive(Clone, Copy, Debug)]
pub struct SlotSpec {
    pub numel: usize,
    pub dtype: ScalarDType,
}

/// Complete static memory assignment computed before execution or CUDA Graph capture.
#[derive(Clone, Debug)]
pub struct MemoryPlan {
    pub locations: Vec<StorageLoc>,
    pub slots: Vec<SlotSpec>,
    /// Total bytes if every live intermediate value got its own unshared buffer.
    pub naive_intermediate_bytes: usize,
    /// Actual pre-allocated intermediate bytes after static liveness slot reuse.
    pub planned_intermediate_bytes: usize,
}

pub struct MemoryPlanner;

impl MemoryPlanner {
    pub fn plan(graph: &IrGraph) -> MemoryPlan {
        let num_vals = graph.values.len();
        let mut locations = vec![StorageLoc::Unused; num_vals];

        // 1. Pin graph inputs, params, and outputs.
        for (slot, &vid) in graph.inputs.iter().enumerate() {
            locations[vid.0 as usize] = StorageLoc::Input(slot);
        }
        for node in &graph.nodes {
            if !node.alive {
                continue;
            }
            if let IrOp::Param { param_idx, .. } = node.op {
                locations[node.outputs[0].0 as usize] = StorageLoc::Param(param_idx);
            }
        }
        // Map outputs (first occurrence wins if duplicated).
        let mut out_map: HashMap<ValueId, usize> = HashMap::new();
        for (out_idx, &vid) in graph.outputs.iter().enumerate() {
            out_map.entry(vid).or_insert(out_idx);
            if matches!(locations[vid.0 as usize], StorageLoc::Unused) {
                locations[vid.0 as usize] = StorageLoc::Output(out_idx);
            }
        }

        // 2. Collect live compute nodes in topological order and compute [def_step, last_use_step].
        let live_nodes: Vec<usize> = graph
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.alive && !n.op.is_source())
            .map(|(i, _)| i)
            .collect();

        let mut def_step: Vec<Option<usize>> = vec![None; num_vals];
        let mut last_use: Vec<usize> = vec![0; num_vals];
        for (step, &nidx) in live_nodes.iter().enumerate() {
            let node = &graph.nodes[nidx];
            for inp in node.op.inputs() {
                last_use[inp.0 as usize] = last_use[inp.0 as usize].max(step);
            }
            for &out_v in &node.outputs {
                def_step[out_v.0 as usize] = Some(step);
                last_use[out_v.0 as usize] = last_use[out_v.0 as usize].max(step);
            }
        }

        // 3. Greedy best-fit linear-scan interval coloring for intermediate values.
        let mut slots: Vec<SlotSpec> = Vec::new();
        let mut slot_free_after: Vec<usize> = Vec::new();
        let mut naive_intermediate_bytes = 0usize;

        for &nidx in &live_nodes {
            let node = &graph.nodes[nidx];
            for &vid in &node.outputs {
                let vi = vid.0 as usize;
                if locations[vi] != StorageLoc::Unused {
                    continue;
                }
                let meta = &graph.values[vi];
                let my_def = def_step[vi].unwrap_or(0);
                let my_end = last_use[vi].max(my_def);
                naive_intermediate_bytes += meta.numel * meta.dtype.byte_size() as usize;

                // Best-fit: reuse an existing slot with matching dtype, free strictly before `my_def`,
                // and capacity >= meta.numel (smallest sufficient slot wins).
                let mut best_slot: Option<usize> = None;
                let mut best_cap = usize::MAX;
                for (s_idx, spec) in slots.iter().enumerate() {
                    if spec.dtype == meta.dtype
                        && slot_free_after[s_idx] < my_def
                        && spec.numel >= meta.numel
                        && spec.numel < best_cap
                    {
                        best_slot = Some(s_idx);
                        best_cap = spec.numel;
                    }
                }
                let chosen = if let Some(s) = best_slot {
                    slot_free_after[s] = my_end;
                    s
                } else {
                    let s = slots.len();
                    slots.push(SlotSpec {
                        numel: meta.numel,
                        dtype: meta.dtype,
                    });
                    slot_free_after.push(my_end);
                    s
                };
                locations[vi] = StorageLoc::Slot(chosen);
            }
        }

        let planned_intermediate_bytes = slots
            .iter()
            .map(|s| s.numel * s.dtype.byte_size() as usize)
            .sum();

        MemoryPlan {
            locations,
            slots,
            naive_intermediate_bytes,
            planned_intermediate_bytes,
        }
    }
}
