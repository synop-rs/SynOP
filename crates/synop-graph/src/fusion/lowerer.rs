use std::collections::{HashMap, HashSet};

use synop_compute::ActivationOp;

use crate::ir::{IrGraph, IrNode, IrOp, NodeId, ValueId};

use super::FusedMicroOp;
use super::partitioner::act_to_tag;

pub(super) struct RegionLowerer {
    pub(super) external_inputs: Vec<ValueId>,
    pub(super) input_broadcast_last_dim: Vec<bool>,
    ext_map: HashMap<(ValueId, bool), u16>,
    val_to_vreg: HashMap<ValueId, u16>,
    /// Tracks single-use `Mul(a, b)` producers so `Add(mul, c)` folds into `Fma(a, b, c)`!
    mul_sources: HashMap<u16, (u16, u16)>,
    pub(super) next_vreg: u16,
    pub(super) ops: Vec<FusedMicroOp>,
    enable_fma_rewrite: bool,
    pub(super) fma_rewrites: usize,
}

impl RegionLowerer {
    pub(super) fn new(enable_fma_rewrite: bool) -> Self {
        Self {
            external_inputs: Vec::new(),
            input_broadcast_last_dim: Vec::new(),
            ext_map: HashMap::new(),
            val_to_vreg: HashMap::new(),
            mul_sources: HashMap::new(),
            next_vreg: 0,
            ops: Vec::new(),
            enable_fma_rewrite,
            fma_rewrites: 0,
        }
    }

    fn alloc_vreg(&mut self) -> u16 {
        let r = self.next_vreg;
        self.next_vreg += 1;
        r
    }

    pub(super) fn bind_value(&mut self, v: ValueId, reg: u16) {
        self.val_to_vreg.insert(v, reg);
    }

    fn get_or_load(&mut self, v: ValueId, broadcast_last_dim: bool) -> u16 {
        if !broadcast_last_dim {
            if let Some(&r) = self.val_to_vreg.get(&v) {
                return r;
            }
        }
        if let Some(&r) = self.ext_map.get(&(v, broadcast_last_dim)) {
            return r;
        }
        let in_idx = self.external_inputs.len() as u16;
        self.external_inputs.push(v);
        self.input_broadcast_last_dim.push(broadcast_last_dim);
        let dst = self.alloc_vreg();
        self.ops.push(FusedMicroOp::LoadInput {
            dst,
            in_idx,
            broadcast_last_dim,
        });
        self.ext_map.insert((v, broadcast_last_dim), dst);
        dst
    }

    pub(super) fn lower_ir_op(
        &mut self,
        op: &IrOp,
        _cluster_set: &HashSet<usize>,
        _graph: &IrGraph,
    ) -> u16 {
        match *op {
            IrOp::Add { a, b } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let dst = self.alloc_vreg();
                if self.enable_fma_rewrite {
                    if let Some(&(ma, mb)) = self.mul_sources.get(&ra) {
                        self.ops.push(FusedMicroOp::Fma {
                            dst,
                            a: ma,
                            b: mb,
                            c: rb,
                        });
                        self.fma_rewrites += 1;
                        return dst;
                    }
                    if let Some(&(ma, mb)) = self.mul_sources.get(&rb) {
                        self.ops.push(FusedMicroOp::Fma {
                            dst,
                            a: ma,
                            b: mb,
                            c: ra,
                        });
                        self.fma_rewrites += 1;
                        return dst;
                    }
                }
                self.ops.push(FusedMicroOp::Add { dst, a: ra, b: rb });
                dst
            }
            IrOp::Sub { a, b } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Sub { dst, a: ra, b: rb });
                dst
            }
            IrOp::Mul { a, b } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul { dst, a: ra, b: rb });
                self.mul_sources.insert(dst, (ra, rb));
                dst
            }
            IrOp::Div { a, b } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Div { dst, a: ra, b: rb });
                dst
            }
            IrOp::Scale { x, factor_bits } => {
                let rx = self.get_or_load(x, false);
                let rc = self.alloc_vreg();
                self.ops.push(FusedMicroOp::ConstF32 {
                    dst: rc,
                    bits: factor_bits,
                });
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul { dst, a: rx, b: rc });
                self.mul_sources.insert(dst, (rx, rc));
                dst
            }
            IrOp::AddConst { x, val_bits } => {
                let rx = self.get_or_load(x, false);
                let rc = self.alloc_vreg();
                self.ops.push(FusedMicroOp::ConstF32 {
                    dst: rc,
                    bits: val_bits,
                });
                let dst = self.alloc_vreg();
                if self.enable_fma_rewrite {
                    if let Some(&(ma, mb)) = self.mul_sources.get(&rx) {
                        self.ops.push(FusedMicroOp::Fma {
                            dst,
                            a: ma,
                            b: mb,
                            c: rc,
                        });
                        self.fma_rewrites += 1;
                        return dst;
                    }
                }
                self.ops.push(FusedMicroOp::Add { dst, a: rx, b: rc });
                dst
            }
            IrOp::MulAdd { a, b, c } => {
                let ra = self.get_or_load(a, false);
                let rb = self.get_or_load(b, false);
                let rc = self.get_or_load(c, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Fma {
                    dst,
                    a: ra,
                    b: rb,
                    c: rc,
                });
                dst
            }
            IrOp::Neg { x } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Neg { dst, x: rx });
                dst
            }
            IrOp::Abs { x } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Abs { dst, x: rx });
                dst
            }
            IrOp::Sqrt { x } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Sqrt { dst, x: rx });
                dst
            }
            IrOp::Rsqrt { x, eps_bits } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Rsqrt {
                    dst,
                    x: rx,
                    eps_bits,
                });
                dst
            }
            IrOp::Exp { x } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Exp { dst, x: rx });
                dst
            }
            IrOp::Softcap { x, cap_bits } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Softcap {
                    dst,
                    x: rx,
                    cap_bits,
                });
                dst
            }
            IrOp::Clamp {
                x,
                min_bits,
                max_bits,
            } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Clamp {
                    dst,
                    x: rx,
                    min_bits,
                    max_bits,
                });
                dst
            }
            IrOp::Activation { x, op } => {
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                let mop = match op {
                    ActivationOp::Relu => FusedMicroOp::Relu { dst, x: rx },
                    ActivationOp::Gelu => FusedMicroOp::Gelu { dst, x: rx },
                    ActivationOp::Silu => FusedMicroOp::Silu { dst, x: rx },
                    ActivationOp::Sigmoid => FusedMicroOp::Sigmoid { dst, x: rx },
                    _ => FusedMicroOp::Tanh { dst, x: rx },
                };
                self.ops.push(mop);
                dst
            }
            IrOp::ActivationBwd { dy, x, op } => {
                let rdy = self.get_or_load(dy, false);
                let rx = self.get_or_load(x, false);
                let dst = self.alloc_vreg();
                let tag = act_to_tag(op).unwrap_or(0);
                self.ops.push(FusedMicroOp::ActBwd {
                    dst,
                    dy: rdy,
                    x: rx,
                    op_tag: tag,
                });
                dst
            }
            IrOp::SwiGlu { gate, up } => {
                let rg = self.get_or_load(gate, false);
                let ru = self.get_or_load(up, false);
                let s = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Silu { dst: s, x: rg });
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul { dst, a: s, b: ru });
                self.mul_sources.insert(dst, (s, ru));
                dst
            }
            IrOp::GatedResidualMix { h, f_x, gate_raw } => {
                let rh = self.get_or_load(h, false);
                let rf = self.get_or_load(f_x, false);
                let rg = self.get_or_load(gate_raw, false);
                let sg = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Sigmoid { dst: sg, x: rg });
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Fma {
                    dst,
                    a: sg,
                    b: rf,
                    c: rh,
                });
                dst
            }
            IrOp::AddBias { x, bias, .. } => {
                let rx = self.get_or_load(x, false);
                let rb = self.get_or_load(bias, true);
                let dst = self.alloc_vreg();
                if self.enable_fma_rewrite {
                    if let Some(&(ma, mb)) = self.mul_sources.get(&rx) {
                        self.ops.push(FusedMicroOp::Fma {
                            dst,
                            a: ma,
                            b: mb,
                            c: rb,
                        });
                        self.fma_rewrites += 1;
                        return dst;
                    }
                }
                self.ops.push(FusedMicroOp::Add { dst, a: rx, b: rb });
                dst
            }
            IrOp::RmsNorm { x, w, eps_bits } => {
                let rx = self.get_or_load(x, false);
                let rstd = self.alloc_vreg();
                self.ops.push(FusedMicroOp::RowRmsRstd {
                    dst: rstd,
                    x: rx,
                    eps_bits,
                });
                // Weight is loaded in Pass 2 (after `RowRmsRstd` barrier!).
                let rw = self.get_or_load(w, true);
                let xr = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul {
                    dst: xr,
                    a: rx,
                    b: rstd,
                });
                let dst = self.alloc_vreg();
                self.ops.push(FusedMicroOp::Mul {
                    dst,
                    a: xr,
                    b: rw,
                });
                self.mul_sources.insert(dst, (xr, rw));
                dst
            }
            _ => unreachable!("non-fusable IrOp reached RegionLowerer"),
        }
    }
}

/// Re-orders `graph.nodes` into a valid topological order (Kahn's algorithm) after in-place
/// multi-node cluster replacement and updates `ValueMeta::producer` and `IrNode::id`.
pub(super) fn topological_compact_nodes(graph: &mut IrGraph) {
    let n = graph.nodes.len();
    let mut indeg = vec![0usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, node) in graph.nodes.iter().enumerate() {
        if !node.alive {
            continue;
        }
        let mut seen_preds: HashSet<usize> = HashSet::new();
        for inp in node.op.inputs() {
            if let Some(prod) = graph.values[inp.0 as usize].producer {
                let p = prod.0 as usize;
                if p != i && graph.nodes[p].alive && seen_preds.insert(p) {
                    adj[p].push(i);
                    indeg[i] += 1;
                }
            }
        }
    }

    // Min-heap (BTreeSet) preserves original node order as deterministic tie-breaker.
    let mut ready = std::collections::BTreeSet::new();
    for i in 0..n {
        if graph.nodes[i].alive && indeg[i] == 0 {
            ready.insert(i);
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(u) = ready.pop_first() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.insert(v);
            }
        }
    }

    // Preserve dead nodes at end (or compact only live nodes — compacting live nodes cleanly
    // keeps `NodeId` dense!).
    let mut old_nodes: Vec<Option<IrNode>> = graph.nodes.drain(..).map(Some).collect();
    let mut new_nodes = Vec::with_capacity(order.len());
    for old_idx in order {
        let Some(mut node) = old_nodes[old_idx].take() else {
            continue;
        };
        node.id = NodeId(new_nodes.len() as u32);
        for &ov in &node.outputs {
            graph.values[ov.0 as usize].producer = Some(node.id);
        }
        new_nodes.push(node);
    }
    graph.nodes = new_nodes;
}
