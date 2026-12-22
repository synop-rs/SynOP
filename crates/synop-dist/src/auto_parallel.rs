//! GSPMD / Alpa-Style Automatic Sharding Propagation & Communication Cost Model
//!
//! Eliminates manual `fully_shard` / `ColwiseParallelLinear` / `redistribute` wiring by
//! automatically propagating [`Placement`] annotations across an SSA computation graph over an
//! N-D `DeviceMesh`, selecting minimum-communication sharding strategies per operator and
//! inserting explicit collective transitions (`AllGather`, `AllReduce`, `ReduceScatter`,
//! `AllToAll`, `HaloExchange`) only where mathematically required.

use synop_compute::{ComputeError, ComputeResult};

use crate::backend::ReduceOp;
use crate::dtensor::Placement;

/// Hardware interconnect bandwidth & latency model per `DeviceMesh` axis.
#[derive(Debug, Clone)]
pub struct AxisInterconnectSpec {
    pub axis_name: String,
    pub axis_size: usize,
    /// Effective unidirectional collective bandwidth in GB/s (e.g., 450.0 for NVLink, 50.0 for IB).
    pub bandwidth_gbps: f64,
    /// Fixed collective launch latency in microseconds.
    pub launch_latency_us: f64,
}

/// Multi-axis cluster interconnect cost model.
#[derive(Debug, Clone)]
pub struct InterconnectCostModel {
    pub axes: Vec<AxisInterconnectSpec>,
    pub elem_bytes: usize,
}

impl InterconnectCostModel {
    /// Standard 2D cluster preset: inter-node `dp` (InfiniBand 50 GB/s) × intra-node `tp` (NVLink 450 GB/s).
    pub fn standard_dp_tp(dp: usize, tp: usize) -> Self {
        Self {
            axes: vec![
                AxisInterconnectSpec {
                    axis_name: "dp".to_string(),
                    axis_size: dp,
                    bandwidth_gbps: 50.0,
                    launch_latency_us: 15.0,
                },
                AxisInterconnectSpec {
                    axis_name: "tp".to_string(),
                    axis_size: tp,
                    bandwidth_gbps: 450.0,
                    launch_latency_us: 3.0,
                },
            ],
            elem_bytes: 2, // BF16 default
        }
    }

    pub fn custom(axes: Vec<AxisInterconnectSpec>, elem_bytes: usize) -> Self {
        Self { axes, elem_bytes }
    }

    /// Estimates `(collective_kind, bytes_per_rank, latency_us)` for transitioning a tensor of
    /// `global_numel` elements from `src` to `dst` along `axis_idx`.
    pub fn transition_cost(
        &self,
        axis_idx: usize,
        global_numel: usize,
        src: Placement,
        dst: Placement,
    ) -> (Option<CollectiveKind>, usize, f64) {
        if src == dst {
            return (None, 0, 0.0);
        }
        let spec = &self.axes[axis_idx];
        let p = spec.axis_size;
        if p <= 1 {
            return (None, 0, 0.0);
        }
        let full_bytes = global_numel * self.elem_bytes;
        let ring_factor = (p - 1) as f64 / (p as f64);

        let (kind, bytes) = match (src, dst) {
            (Placement::Shard(_), Placement::Replicate) => (
                CollectiveKind::AllGather,
                (full_bytes as f64 * ring_factor) as usize,
            ),
            (Placement::Partial(_), Placement::Replicate) => (
                CollectiveKind::AllReduce,
                (2.0 * full_bytes as f64 * ring_factor) as usize,
            ),
            (Placement::Partial(_), Placement::Shard(_)) => (
                CollectiveKind::ReduceScatter,
                (full_bytes as f64 * ring_factor) as usize,
            ),
            (Placement::Shard(a), Placement::Shard(b)) if a != b => (
                CollectiveKind::AllToAll,
                (full_bytes as f64 * ring_factor / (p as f64)) as usize,
            ),
            (Placement::Replicate, Placement::Shard(_)) => {
                // Local slice: zero communication!
                return (None, 0, 0.0);
            }
            (Placement::Replicate, Placement::Partial(_))
            | (Placement::Shard(_), Placement::Partial(_)) => (
                CollectiveKind::LocalScale,
                0,
            ),
            _ => return (None, 0, 0.0),
        };
        if bytes == 0 {
            return (Some(kind), 0, 0.0);
        }
        let xfer_us = (bytes as f64) / (spec.bandwidth_gbps * 1e3); // bytes / (GB/s * 1e3) = us
        (Some(kind), bytes, spec.launch_latency_us + xfer_us)
    }
}

/// Collective primitive inserted by the auto-sharding propagator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectiveKind {
    AllGather,
    AllReduce,
    ReduceScatter,
    AllToAll,
    HaloExchange,
    LocalScale,
}

/// Supported SSA operator semantics for sharding propagation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrOpKind {
    Input,
    Parameter,
    MatMul { transpose_b: bool },
    Elementwise,
    Softmax { axis: usize },
    LayerNorm { axis: usize },
    Attention { causal: bool },
    ConvSpatial { spatial_dim: usize, halo_width: usize },
    Reduce { axis: usize },
}

/// Single node in the SSA graph fed to [`AutoShardingPropagator`].
#[derive(Debug, Clone)]
pub struct ShardingGraphNode {
    pub id: usize,
    pub name: String,
    pub op: IrOpKind,
    pub inputs: Vec<usize>,
    pub output_shape: Vec<usize>,
    /// Optional user-pinned placements per mesh axis (overrides auto search when `Some`).
    pub pinned_placements: Option<Vec<Placement>>,
}

/// Explicit collective redistribution inserted on a graph edge `src_node -> dst_node`.
#[derive(Debug, Clone, PartialEq)]
pub struct RedistributeInsertion {
    pub src_node: usize,
    pub dst_node: usize,
    pub mesh_axis: usize,
    pub from: Placement,
    pub to: Placement,
    pub collective: CollectiveKind,
    pub bytes_per_rank: usize,
    pub estimated_us: f64,
}

/// Complete distributed execution plan produced by [`AutoShardingPropagator`].
#[derive(Debug, Clone)]
pub struct ShardingPlan {
    pub node_placements: Vec<Vec<Placement>>,
    pub insertions: Vec<RedistributeInsertion>,
    pub total_comm_bytes_per_rank: usize,
    pub total_estimated_comm_us: f64,
}

/// GSPMD / Alpa-style automatic sharding propagator over an N-D `DeviceMesh`.
pub struct AutoShardingPropagator {
    cost_model: InterconnectCostModel,
}

impl AutoShardingPropagator {
    pub fn new(cost_model: InterconnectCostModel) -> Self {
        Self { cost_model }
    }

    /// Propagates optimal `Placement` vectors across `nodes` (assumed topologically sorted) and
    /// returns the complete [`ShardingPlan`] with minimum-communication collective insertions.
    pub fn propagate(&self, nodes: &[ShardingGraphNode]) -> ComputeResult<ShardingPlan> {
        if nodes.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "AutoShardingPropagator requires at least 1 graph node",
            ));
        }
        let ndim = self.cost_model.axes.len();
        let mut placements: Vec<Vec<Placement>> = vec![vec![Placement::Replicate; ndim]; nodes.len()];
        let mut insertions: Vec<RedistributeInsertion> = Vec::new();

        for (idx, node) in nodes.iter().enumerate() {
            if node.id != idx {
                return Err(ComputeError::InvalidArgument(
                    "ShardingGraphNode ids must be contiguous 0..N in topological order",
                ));
            }
            if let Some(ref pinned) = node.pinned_placements {
                if pinned.len() != ndim {
                    return Err(ComputeError::InvalidArgument(
                        "pinned_placements length must match DeviceMesh ndim",
                    ));
                }
                placements[idx] = pinned.clone();
                continue;
            }

            let out_rank = node.output_shape.len();
            let mut chosen = vec![Placement::Replicate; ndim];

            for axis in 0..ndim {
                let p_size = self.cost_model.axes[axis].axis_size;
                if p_size <= 1 {
                    chosen[axis] = Placement::Replicate;
                    continue;
                }
                chosen[axis] = match &node.op {
                    IrOpKind::Input | IrOpKind::Parameter => Placement::Replicate,

                    IrOpKind::MatMul { transpose_b } => {
                        if node.inputs.len() != 2 {
                            return Err(ComputeError::InvalidArgument(
                                "MatMul node requires exactly 2 inputs",
                            ));
                        }
                        let a_id = node.inputs[0];
                        let b_id = node.inputs[1];
                        let a_p = placements[a_id][axis];
                        let b_p = placements[b_id][axis];
                        let a_rank = nodes[a_id].output_shape.len();
                        let a_k_dim = a_rank.saturating_sub(1);
                        let (b_k_dim, b_out_dim) = if *transpose_b { (1, 0) } else { (0, 1) };
                        let out_last = out_rank.saturating_sub(1);

                        // Candidate valid contraction rules:
                        // 1. Batch / row sharding: A=Shard(0), B=Replicate -> Out=Shard(0)
                        // 2. Column-Parallel TP:   A=Replicate, B=Shard(b_out_dim) -> Out=Shard(out_last)
                        // 3. Row-Parallel TP:      A=Shard(a_k_dim), B=Shard(b_k_dim) -> Out=Partial
                        let a_numel: usize = nodes[a_id].output_shape.iter().product();
                        let b_numel: usize = nodes[b_id].output_shape.iter().product();
                        let out_numel: usize = node.output_shape.iter().product();

                        let mut candidates: Vec<(Placement, Placement, Placement)> = vec![
                            (Placement::Replicate, Placement::Replicate, Placement::Replicate),
                        ];
                        if a_rank >= 2 && node.output_shape[0] % p_size == 0 {
                            candidates.push((
                                Placement::Shard(0),
                                Placement::Replicate,
                                Placement::Shard(0),
                            ));
                        }
                        if node.output_shape[out_last] % p_size == 0
                            && nodes[b_id].output_shape[b_out_dim] % p_size == 0
                        {
                            candidates.push((
                                Placement::Replicate,
                                Placement::Shard(b_out_dim),
                                Placement::Shard(out_last),
                            ));
                        }
                        if nodes[a_id].output_shape[a_k_dim] % p_size == 0
                            && nodes[b_id].output_shape[b_k_dim] % p_size == 0
                        {
                            candidates.push((
                                Placement::Shard(a_k_dim),
                                Placement::Shard(b_k_dim),
                                Placement::Partial(ReduceOp::Sum),
                            ));
                        }

                        // Pick minimum-communication candidate (preferring sharded tie-breaker).
                        let mut best = (Placement::Replicate, Placement::Replicate, Placement::Replicate);
                        let mut best_cost = f64::INFINITY;
                        for (req_a, req_b, out_p) in candidates {
                            let (_, _, ca) =
                                self.cost_model.transition_cost(axis, a_numel, a_p, req_a);
                            let (_, _, cb) =
                                self.cost_model.transition_cost(axis, b_numel, b_p, req_b);
                            // Add mild penalty if output is Partial (will eventually need AllReduce/RS)
                            let partial_pen = if matches!(out_p, Placement::Partial(_)) {
                                let (_, _, cp) = self.cost_model.transition_cost(
                                    axis,
                                    out_numel,
                                    out_p,
                                    Placement::Replicate,
                                );
                                cp * 0.5
                            } else {
                                0.0
                            };
                            let total = ca + cb + partial_pen;
                            let is_better = total < best_cost - 1e-9
                                || ((total - best_cost).abs() <= 1e-9
                                    && out_p != Placement::Replicate
                                    && best.2 == Placement::Replicate);
                            if is_better {
                                best_cost = total;
                                best = (req_a, req_b, out_p);
                            }
                        }

                        // Record any required input redistribution on edges a->idx, b->idx.
                        for (src_id, src_p, req_p, numel) in [
                            (a_id, a_p, best.0, a_numel),
                            (b_id, b_p, best.1, b_numel),
                        ] {
                            if let (Some(coll), bytes, us) =
                                self.cost_model.transition_cost(axis, numel, src_p, req_p)
                            {
                                if bytes > 0 {
                                    insertions.push(RedistributeInsertion {
                                        src_node: src_id,
                                        dst_node: idx,
                                        mesh_axis: axis,
                                        from: src_p,
                                        to: req_p,
                                        collective: coll,
                                        bytes_per_rank: bytes,
                                        estimated_us: us,
                                    });
                                }
                            }
                        }
                        best.2
                    }

                    IrOpKind::Elementwise => {
                        let in0 = node.inputs[0];
                        let p0 = placements[in0][axis];
                        // Partial inputs must be reduced before non-linear elementwise ops.
                        if matches!(p0, Placement::Partial(_)) {
                            let numel: usize = nodes[in0].output_shape.iter().product();
                            let (coll, bytes, us) = self.cost_model.transition_cost(
                                axis,
                                numel,
                                p0,
                                Placement::Replicate,
                            );
                            if let Some(c) = coll {
                                insertions.push(RedistributeInsertion {
                                    src_node: in0,
                                    dst_node: idx,
                                    mesh_axis: axis,
                                    from: p0,
                                    to: Placement::Replicate,
                                    collective: c,
                                    bytes_per_rank: bytes,
                                    estimated_us: us,
                                });
                            }
                            Placement::Replicate
                        } else {
                            p0
                        }
                    }

                    IrOpKind::Softmax { axis: red_axis }
                    | IrOpKind::LayerNorm { axis: red_axis }
                    | IrOpKind::Reduce { axis: red_axis } => {
                        let in0 = node.inputs[0];
                        let p0 = placements[in0][axis];
                        if p0 == Placement::Shard(*red_axis) || matches!(p0, Placement::Partial(_)) {
                            let numel: usize = nodes[in0].output_shape.iter().product();
                            let (coll, bytes, us) = self.cost_model.transition_cost(
                                axis,
                                numel,
                                p0,
                                Placement::Replicate,
                            );
                            if let Some(c) = coll {
                                insertions.push(RedistributeInsertion {
                                    src_node: in0,
                                    dst_node: idx,
                                    mesh_axis: axis,
                                    from: p0,
                                    to: Placement::Replicate,
                                    collective: c,
                                    bytes_per_rank: bytes,
                                    estimated_us: us,
                                });
                            }
                            Placement::Replicate
                        } else {
                            p0
                        }
                    }

                    IrOpKind::Attention { .. } => {
                        // Preserves Batch (0), Sequence/CP (1), or Head/TP (2) sharding directly.
                        let q_id = node.inputs[0];
                        let pq = placements[q_id][axis];
                        if matches!(pq, Placement::Partial(_)) {
                            Placement::Replicate
                        } else {
                            pq
                        }
                    }

                    IrOpKind::ConvSpatial {
                        spatial_dim,
                        halo_width,
                    } => {
                        let in0 = node.inputs[0];
                        let p0 = placements[in0][axis];
                        if p0 == Placement::Shard(*spatial_dim) && *halo_width > 0 {
                            // Insert lightweight HaloExchange (2 * halo_width boundary slice) instead of full AllGather!
                            let mut slice_elems = 1usize;
                            for (d_i, &sz) in nodes[in0].output_shape.iter().enumerate() {
                                slice_elems *= if d_i == *spatial_dim {
                                    *halo_width * 2
                                } else {
                                    sz
                                };
                            }
                            let bytes = slice_elems * self.cost_model.elem_bytes;
                            let spec = &self.cost_model.axes[axis];
                            let us = spec.launch_latency_us
                                + (bytes as f64) / (spec.bandwidth_gbps * 1e3);
                            insertions.push(RedistributeInsertion {
                                src_node: in0,
                                dst_node: idx,
                                mesh_axis: axis,
                                from: p0,
                                to: p0,
                                collective: CollectiveKind::HaloExchange,
                                bytes_per_rank: bytes,
                                estimated_us: us,
                            });
                        }
                        p0
                    }
                };
            }

            placements[idx] = chosen;
        }

        let total_comm_bytes_per_rank = insertions.iter().map(|i| i.bytes_per_rank).sum();
        let total_estimated_comm_us = insertions.iter().map(|i| i.estimated_us).sum();
        Ok(ShardingPlan {
            node_placements: placements,
            insertions,
            total_comm_bytes_per_rank,
            total_estimated_comm_us,
        })
    }
}
