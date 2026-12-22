use std::collections::{HashMap, HashSet};

use synop_compute::ActivationOp;

use crate::ir::{IrGraph, IrNode, IrOp, NodeId, ValueId};

use super::lowerer::{RegionLowerer, topological_compact_nodes};
use super::{FusedMicroOp, FusedRegionIr, FusedRegionKind};

// ============================================================================
// Generalized Convex DAG Subgraph Partitioner (`FusionPartitioner`)
// ============================================================================

/// Policy governing how aggressively [`general_fusion_pass`] groups fusable DAG nodes.
#[derive(Clone, Copy, Debug)]
pub struct FusionPolicy {
    /// Minimum number of original IR nodes required to emit a `FusedRegion` (default: `2`).
    pub min_cluster_ops: usize,
    /// When `true`, even a single complex fusable op (`SwiGlu`, `GatedResidualMix`, `Softcap`,
    /// `RmsNorm`, `Activation`) is wrapped into a `FusedRegion` so native AVX2 JIT compiles it.
    pub wrap_single_jittable: bool,
    /// Allow fusing `Pre-ops -> RmsNorm -> Post-ops` into a single `RowRmsNormFused` kernel.
    pub fuse_rmsnorm_chains: bool,
    /// Perform algebraic `a * b + c -> Fma(a, b, c)` canonicalization inside fused regions.
    pub enable_fma_rewrite: bool,
}

impl Default for FusionPolicy {
    fn default() -> Self {
        Self {
            min_cluster_ops: 2,
            wrap_single_jittable: false,
            fuse_rmsnorm_chains: true,
            enable_fma_rewrite: true,
        }
    }
}

/// Telemetry returned by [`general_fusion_pass`].
#[derive(Clone, Debug, Default)]
pub struct GeneralFusionReport {
    pub regions_created: usize,
    pub nodes_absorbed: usize,
    pub elementwise_regions: usize,
    pub rmsnorm_fused_regions: usize,
    pub fma_rewrites: usize,
}

pub(super) fn act_to_tag(op: ActivationOp) -> Option<u8> {
    match op {
        ActivationOp::Relu => Some(0),
        ActivationOp::Gelu => Some(1),
        ActivationOp::Silu => Some(2),
        ActivationOp::Sigmoid => Some(3),
        ActivationOp::Tanh => Some(4),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FusableClass {
    None,
    Elementwise,
    /// `AddBias` along last dim (requires 2D broadcast).
    BroadcastLastDim,
    /// `RmsNorm` (introduces a row reduction barrier).
    RowRmsNorm,
}

fn classify_fusable(graph: &IrGraph, node: &IrNode) -> FusableClass {
    if !node.alive || node.outputs.len() != 1 {
        return FusableClass::None;
    }
    let out_meta = &graph.values[node.outputs[0].0 as usize];
    if out_meta.dtype != synop_dtype::ScalarDType::F32 {
        return FusableClass::None;
    }
    match &node.op {
        IrOp::Add { .. }
        | IrOp::Sub { .. }
        | IrOp::Mul { .. }
        | IrOp::Div { .. }
        | IrOp::Scale { .. }
        | IrOp::AddConst { .. }
        | IrOp::MulAdd { .. }
        | IrOp::Neg { .. }
        | IrOp::Abs { .. }
        | IrOp::Sqrt { .. }
        | IrOp::Rsqrt { .. }
        | IrOp::Exp { .. }
        | IrOp::Softcap { .. }
        | IrOp::Clamp { .. }
        | IrOp::SwiGlu { .. }
        | IrOp::GatedResidualMix { .. } => FusableClass::Elementwise,
        IrOp::Activation { op, .. } | IrOp::ActivationBwd { op, .. } => {
            if act_to_tag(*op).is_some() {
                FusableClass::Elementwise
            } else {
                FusableClass::None
            }
        }
        IrOp::AddBias { axis, .. } => {
            if !out_meta.dims.is_empty() && *axis == out_meta.dims.len() - 1 {
                FusableClass::BroadcastLastDim
            } else {
                FusableClass::None
            }
        }
        IrOp::RmsNorm { .. } => {
            if !out_meta.dims.is_empty() {
                FusableClass::RowRmsNorm
            } else {
                FusableClass::None
            }
        }
        _ => FusableClass::None,
    }
}

fn is_single_jittable_worthwhile(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::SwiGlu { .. }
            | IrOp::GatedResidualMix { .. }
            | IrOp::Softcap { .. }
            | IrOp::Activation { .. }
            | IrOp::ActivationBwd { .. }
            | IrOp::RmsNorm { .. }
            | IrOp::MulAdd { .. }
            | IrOp::Clamp { .. }
            | IrOp::Rsqrt { .. }
            | IrOp::Exp { .. }
    )
}

/// Checks whether merging `cand` into `cluster` keeps the quotient graph strictly acyclic
/// (convexity check: no path `u -> w -> cand` with `u ∈ cluster` and `w ∉ cluster`).
fn is_convex_addition(
    graph: &IrGraph,
    cluster_set: &HashSet<usize>,
    cand: usize,
) -> bool {
    // Walk backwards from `cand`'s direct inputs that are NOT in `cluster_set`.
    // If any of them transitively depends on a node inside `cluster_set`, merging `cand`
    // into `cluster_set` would create a cycle `cluster -> outside -> cluster`!
    let mut stack: Vec<usize> = Vec::new();
    let mut visited: HashSet<usize> = HashSet::new();
    for inp in graph.nodes[cand].op.inputs() {
        if let Some(prod) = graph.values[inp.0 as usize].producer {
            let p = prod.0 as usize;
            if !cluster_set.contains(&p) && graph.nodes[p].alive && visited.insert(p) {
                stack.push(p);
            }
        }
    }
    while let Some(cur) = stack.pop() {
        for inp in graph.nodes[cur].op.inputs() {
            if let Some(prod) = graph.values[inp.0 as usize].producer {
                let p = prod.0 as usize;
                if cluster_set.contains(&p) {
                    return false;
                }
                if graph.nodes[p].alive && visited.insert(p) {
                    stack.push(p);
                }
            }
        }
    }
    true
}

/// Runs the generalized DAG subgraph fusion pass over `graph`, replacing maximal convex
/// fusable clusters with [`IrOp::FusedRegion`] nodes and re-sorting topologically.
pub fn general_fusion_pass(graph: &mut IrGraph, policy: FusionPolicy) -> GeneralFusionReport {
    let mut report = GeneralFusionReport::default();
    let n_nodes = graph.nodes.len();
    if n_nodes == 0 {
        return report;
    }

    // Build consumer adjacency list for horizontal & vertical cluster growth.
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); graph.values.len()];
    for (nidx, node) in graph.nodes.iter().enumerate() {
        if !node.alive {
            continue;
        }
        for inp in node.op.inputs() {
            consumers[inp.0 as usize].push(nidx);
        }
    }

    let mut assigned = vec![false; n_nodes];
    let mut clusters: Vec<(Vec<usize>, bool, bool)> = Vec::new(); // (node_indices, has_rms, has_bc)

    for seed in 0..n_nodes {
        if assigned[seed] {
            continue;
        }
        let seed_cls = classify_fusable(graph, &graph.nodes[seed]);
        if seed_cls == FusableClass::None {
            continue;
        }
        if seed_cls == FusableClass::RowRmsNorm && !policy.fuse_rmsnorm_chains {
            continue;
        }

        let seed_epoch = graph.nodes[seed].remat_epoch;
        let seed_dims = graph.values[graph.nodes[seed].outputs[0].0 as usize].dims.clone();
        let mut cluster = vec![seed];
        let mut cluster_set: HashSet<usize> = HashSet::new();
        cluster_set.insert(seed);
        let mut has_rms = seed_cls == FusableClass::RowRmsNorm;
        let mut has_bc = seed_cls == FusableClass::BroadcastLastDim;

        // Greedily grow cluster forward through fusable consumers with matching `(dims, remat_epoch)`
        // and at most one `RmsNorm` reduction barrier per region!
        let mut frontier_pos = 0usize;
        while frontier_pos < cluster.len() {
            let cur = cluster[frontier_pos];
            frontier_pos += 1;
            let cur_out = graph.nodes[cur].outputs[0];

            let mut next_cands = consumers[cur_out.0 as usize].clone();
            next_cands.sort_unstable();
            next_cands.dedup();

            for cand in next_cands {
                if assigned[cand] || cluster_set.contains(&cand) {
                    continue;
                }
                let cls = classify_fusable(graph, &graph.nodes[cand]);
                if cls == FusableClass::None {
                    continue;
                }
                if graph.nodes[cand].remat_epoch != seed_epoch {
                    continue;
                }
                let cand_dims = &graph.values[graph.nodes[cand].outputs[0].0 as usize].dims;
                if *cand_dims != seed_dims {
                    continue;
                }
                if cls == FusableClass::RowRmsNorm {
                    if !policy.fuse_rmsnorm_chains || has_rms {
                        continue;
                    }
                }
                if !is_convex_addition(graph, &cluster_set, cand) {
                    continue;
                }
                if cls == FusableClass::RowRmsNorm {
                    has_rms = true;
                }
                if cls == FusableClass::BroadcastLastDim {
                    has_bc = true;
                }
                cluster.push(cand);
                cluster_set.insert(cand);
            }
        }

        // Also absorb fusable direct producers of any node in `cluster` (handles binary ops like
        // `SwiGlu(gate_chain, up_chain)` or `Add(branch_a, branch_b)` into a single fused kernel!).
        let mut changed = true;
        while changed {
            changed = false;
            let snapshot = cluster.clone();
            for &member in &snapshot {
                for inp in graph.nodes[member].op.inputs() {
                    let Some(prod) = graph.values[inp.0 as usize].producer else {
                        continue;
                    };
                    let p = prod.0 as usize;
                    if assigned[p] || cluster_set.contains(&p) {
                        continue;
                    }
                    let cls = classify_fusable(graph, &graph.nodes[p]);
                    if cls == FusableClass::None {
                        continue;
                    }
                    if graph.nodes[p].remat_epoch != seed_epoch {
                        continue;
                    }
                    let p_dims = &graph.values[graph.nodes[p].outputs[0].0 as usize].dims;
                    if *p_dims != seed_dims {
                        continue;
                    }
                    if cls == FusableClass::RowRmsNorm {
                        if !policy.fuse_rmsnorm_chains || has_rms {
                            continue;
                        }
                    }
                    // Adding producer `p` into `cluster` is convex iff no node outside `cluster`
                    // lies on a path from `p` into `cluster`.
                    let mut test_set = cluster_set.clone();
                    test_set.insert(p);
                    let mut ok = true;
                    // Check forward from `p`'s outside consumers: none may reach `cluster_set`.
                    let mut fstack = Vec::new();
                    let mut fvis = HashSet::new();
                    for &c in &consumers[graph.nodes[p].outputs[0].0 as usize] {
                        if !test_set.contains(&c) && graph.nodes[c].alive && fvis.insert(c) {
                            fstack.push(c);
                        }
                    }
                    'fwd: while let Some(w) = fstack.pop() {
                        for &out_v in &graph.nodes[w].outputs {
                            for &c2 in &consumers[out_v.0 as usize] {
                                if test_set.contains(&c2) {
                                    ok = false;
                                    break 'fwd;
                                }
                                if graph.nodes[c2].alive && fvis.insert(c2) {
                                    fstack.push(c2);
                                }
                            }
                        }
                    }
                    if !ok {
                        continue;
                    }
                    if cls == FusableClass::RowRmsNorm {
                        has_rms = true;
                    }
                    if cls == FusableClass::BroadcastLastDim {
                        has_bc = true;
                    }
                    cluster.push(p);
                    cluster_set.insert(p);
                    changed = true;
                }
            }
        }

        // Order cluster nodes in topological order (since original graph is topologically ordered).
        cluster.sort_unstable();

        // For `RowRmsNormFused`, verify that all nodes before the `RmsNorm` node don't depend on
        // post-`RmsNorm` nodes, and that any pre-barrier nodes feed into or run parallel with it.
        // Because `cluster` is sorted in topological order, if there's an RmsNorm at index `pos`,
        // every node `< pos` is already topologically before `RmsNorm` and every node `> pos` is
        // after! (If a node `> pos` doesn't depend on `RmsNorm`, running it in Pass 2 is still 100%
        // semantically identical because Pass 2 recomputes pre-ops!)
        let should_emit = cluster.len() >= policy.min_cluster_ops
            || (policy.wrap_single_jittable
                && cluster.len() == 1
                && is_single_jittable_worthwhile(&graph.nodes[cluster[0]].op));

        if should_emit {
            for &idx in &cluster {
                assigned[idx] = true;
            }
            clusters.push((cluster, has_rms, has_bc));
        }
    }

    if clusters.is_empty() {
        return report;
    }

    let graph_output_set: HashSet<ValueId> = graph.outputs.iter().copied().collect();

    // Lower each cluster into a `FusedRegionIr` and replace its anchor node.
    for (cluster, has_rms, has_bc) in clusters {
        let cluster_set: HashSet<usize> = cluster.iter().copied().collect();
        let Some(&anchor) = cluster.last() else {
            continue;
        };
        let first_meta = &graph.values[graph.nodes[cluster[0]].outputs[0].0 as usize];
        let total_elems = first_meta.numel;
        let cols = *first_meta.dims.last().unwrap_or(&1) as usize;
        let rows = if cols > 0 { total_elems / cols } else { 0 };

        let kind = if has_rms {
            FusedRegionKind::RowRmsNormFused { rows, cols }
        } else if has_bc {
            FusedRegionKind::Elementwise2D { rows, cols }
        } else {
            FusedRegionKind::Elementwise1D { total_elems }
        };

        // Determine external outputs: any value produced inside `cluster` that is either a graph
        // output or consumed by a live node outside `cluster`.
        let mut ext_outputs: Vec<ValueId> = Vec::new();
        for &nidx in &cluster {
            let out_v = graph.nodes[nidx].outputs[0];
            let used_outside = graph_output_set.contains(&out_v)
                || consumers[out_v.0 as usize]
                    .iter()
                    .any(|&c| graph.nodes[c].alive && !cluster_set.contains(&c));
            if used_outside {
                ext_outputs.push(out_v);
            }
        }
        if ext_outputs.is_empty() {
            continue;
        }
        let ext_out_index: HashMap<ValueId, u16> = ext_outputs
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u16))
            .collect();

        // Lower cluster SSA nodes into `FusedMicroOp` tape.
        let mut builder = RegionLowerer::new(policy.enable_fma_rewrite);

        // If `has_rms`, partition into `(pre_nodes, rms_node, post_nodes)` so all pre-ops execute
        // strictly before `RowRmsRstd` and all post-ops strictly after!
        let ordered_nodes: Vec<usize> = if has_rms {
            let Some(&rms_nidx) = cluster
                .iter()
                .find(|&&i| matches!(graph.nodes[i].op, IrOp::RmsNorm { .. }))
            else {
                continue;
            };
            // Compute transitive dependencies of `rms_nidx` inside `cluster` -> strictly pre.
            let mut dep_of_rms: HashSet<usize> = HashSet::new();
            let mut st = vec![rms_nidx];
            while let Some(u) = st.pop() {
                for inp in graph.nodes[u].op.inputs() {
                    if let Some(p) = graph.values[inp.0 as usize].producer {
                        let pi = p.0 as usize;
                        if cluster_set.contains(&pi) && dep_of_rms.insert(pi) {
                            st.push(pi);
                        }
                    }
                }
            }
            let mut pre = Vec::new();
            let mut post = Vec::new();
            for &i in &cluster {
                if i == rms_nidx {
                    continue;
                }
                if dep_of_rms.contains(&i) {
                    pre.push(i);
                } else {
                    post.push(i);
                }
            }
            let mut out = pre;
            out.push(rms_nidx);
            out.extend(post);
            out
        } else {
            cluster.clone()
        };

        for &nidx in &ordered_nodes {
            let node = &graph.nodes[nidx];
            let out_v = node.outputs[0];
            let out_reg = builder.lower_ir_op(&node.op, &cluster_set, graph);
            builder.bind_value(out_v, out_reg);
            if let Some(&o_idx) = ext_out_index.get(&out_v) {
                builder.ops.push(FusedMicroOp::StoreOutput {
                    out_idx: o_idx,
                    src: out_reg,
                });
            }
        }

        let fma_count = builder.fma_rewrites;
        let mut region = FusedRegionIr {
            kind: kind.clone(),
            external_inputs: builder.external_inputs,
            input_broadcast_last_dim: builder.input_broadcast_last_dim,
            num_outputs: ext_outputs.len(),
            num_vregs: builder.next_vreg,
            ops: builder.ops,
            fused_node_count: cluster.len(),
        };
        region.compact_vregs();

        // Install `FusedRegion` at `anchor` and mark all other absorbed nodes dead.
        for &nidx in &cluster {
            if nidx != anchor {
                graph.nodes[nidx].alive = false;
            }
        }
        graph.nodes[anchor].op = IrOp::FusedRegion {
            region: Box::new(region),
        };
        graph.nodes[anchor].outputs = ext_outputs.clone();
        for &ov in &ext_outputs {
            graph.values[ov.0 as usize].producer = Some(NodeId(anchor as u32));
        }

        report.regions_created += 1;
        report.nodes_absorbed += cluster.len();
        report.fma_rewrites += fma_count;
        match kind {
            FusedRegionKind::RowRmsNormFused { .. } => report.rmsnorm_fused_regions += 1,
            FusedRegionKind::Elementwise1D { .. } | FusedRegionKind::Elementwise2D { .. } => {
                report.elementwise_regions += 1;
            }
        }
    }

    // Re-sort live nodes into strict topological order so `anchor` placement never precedes any
    // external input or follows any consumer.
    topological_compact_nodes(graph);
    report
}
