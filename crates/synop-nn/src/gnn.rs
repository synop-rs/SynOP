//! Full-Stack Graph Neural Network (GNN) & Graph Transformer Modules (`synop-nn::gnn`).
//!
//! Built directly on L2 `synop-tensor::sparse_spatial` (`scatter_reduce`, `scatter_softmax`):
//! - [`GraphBatch`]: Batched homogeneous & heterogeneous graph container.
//! - [`GatV2Conv`]: Dynamic Multi-Head Graph Attention (Brody et al., ICLR 2022) via `scatter_softmax`.
//! - [`GraphSageConv`]: Mean/Max inductive neighborhood aggregation + L2 normalization.
//! - [`GinConv`]: Graph Isomorphism Network with learnable `eps` + 2-layer MLP (1-WL optimal).
//! - [`MpnnEdgeConv`]: Edge-feature-conditioned Message Passing Neural Network layer.
//! - [`RGcnConv`]: Relational GCN with basis decomposition for heterogeneous knowledge graphs.
//! - [`GlobalGraphPool`]: Graph-level `Sum`/`Mean`/`Max` readout.
//! - [`GraphTransformerGpsBlock`]: GPS hybrid (Local GATv2 MPNN + Global Self-Attention, `PortModule`).

use synop_compute::{
    activation, add, sdpa, transpose_12, ActivationOp, ComputeContext, ComputeError, ComputeResult,
    DenseTensor,
};
use synop_tensor::{scatter_reduce, scatter_softmax, ScatterReduceOp, Tensor};

use crate::layers::{Linear, RmsNorm, SplitMix64};
use crate::module::{
    join_param_path, Module, NoopParamOverlay, ParamOverlay, PortModule, TensorPacket, UnaryModule,
};

/// Batched graph container supporting homogeneous and heterogeneous graphs.
#[derive(Clone)]
pub struct GraphBatch {
    pub num_nodes: usize,
    pub edge_src: Vec<usize>,
    pub edge_dst: Vec<usize>,
    pub edge_attr: Option<DenseTensor>,
    pub edge_type: Option<Vec<usize>>,
    /// Per-node graph membership (`0..num_graphs`) for batched graph pooling.
    pub node_graph_id: Vec<usize>,
    pub num_graphs: usize,
}

impl GraphBatch {
    pub fn homogeneous(num_nodes: usize, edge_src: Vec<usize>, edge_dst: Vec<usize>) -> ComputeResult<Self> {
        if num_nodes == 0 || edge_src.len() != edge_dst.len() {
            return Err(ComputeError::InvalidArgument(
                "GraphBatch::homogeneous: invalid num_nodes or edge length mismatch",
            ));
        }
        if edge_src.iter().any(|&i| i >= num_nodes) || edge_dst.iter().any(|&i| i >= num_nodes) {
            return Err(ComputeError::InvalidArgument("GraphBatch: edge index out of bounds"));
        }
        Ok(Self {
            num_nodes,
            edge_src,
            edge_dst,
            edge_attr: None,
            edge_type: None,
            node_graph_id: vec![0; num_nodes],
            num_graphs: 1,
        })
    }

    pub fn with_edge_attr(mut self, attr: DenseTensor) -> Self {
        self.edge_attr = Some(attr);
        self
    }

    pub fn with_edge_type(mut self, edge_type: Vec<usize>) -> Self {
        self.edge_type = Some(edge_type);
        self
    }

    pub fn with_graph_ids(mut self, node_graph_id: Vec<usize>, num_graphs: usize) -> Self {
        self.node_graph_id = node_graph_id;
        self.num_graphs = num_graphs;
        self
    }
}

#[inline]
fn tensor_err_to_compute(_e: synop_tensor::TensorError) -> ComputeError {
    ComputeError::InvalidArgument("synop-tensor sparse/scatter error")
}

#[inline]
fn leaky_relu(x: f32, neg_slope: f32) -> f32 {
    if x >= 0.0 { x } else { neg_slope * x }
}

// ============================================================================
// 1. GATv2Conv (Brody et al., ICLR 2022) — Dynamic Multi-Head Graph Attention
// ============================================================================

/// Multi-head GATv2 convolution:
/// `e_{ij}^{(h)} = a_h^T LeakyReLU(W_l h_i + W_r h_j)` -> `alpha = scatter_softmax(e, dst)`
/// -> `h'_j = concat_h(sum_{i->j} alpha_{ij}^{(h)} (W_r h_i)^{(h)})`.
pub struct GatV2Conv {
    pub in_dim: usize,
    pub out_head_dim: usize,
    pub num_heads: usize,
    pub neg_slope: f32,
    pub w_src: Linear,
    pub w_dst: Linear,
    /// Attention scoring vectors `[num_heads, out_head_dim]`.
    pub attn_vec: DenseTensor,
    pub bias: DenseTensor,
}

impl GatV2Conv {
    pub fn new(
        ctx: &ComputeContext,
        in_dim: usize,
        out_head_dim: usize,
        num_heads: usize,
        neg_slope: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let total_out = out_head_dim * num_heads;
        let w_src = Linear::new(ctx, in_dim, total_out, rng)?;
        let w_dst = Linear::new(ctx, in_dim, total_out, rng)?;
        let std = (1.0 / (out_head_dim as f32)).sqrt();
        let a_data: Vec<f32> = (0..total_out).map(|_| rng.next_normal(std)).collect();
        let attn_vec =
            DenseTensor::from_f32_slice(ctx, &[num_heads as i64, out_head_dim as i64], &a_data)?;
        let bias = DenseTensor::zeros_f32(ctx, &[total_out as i64])?;
        Ok(Self {
            in_dim,
            out_head_dim,
            num_heads,
            neg_slope,
            w_src,
            w_dst,
            attn_vec,
            bias,
        })
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let total_out = self.num_heads * self.out_head_dim;
        let h_src = self.w_src.forward_infer(ctx, x)?.to_vec::<f32>(ctx)?;
        let h_dst = self.w_dst.forward_infer(ctx, x)?.to_vec::<f32>(ctx)?;
        let a_vec = self.attn_vec.to_vec::<f32>(ctx)?;
        let bias = self.bias.to_vec::<f32>(ctx)?;

        let e_cnt = graph.edge_src.len();
        if e_cnt == 0 {
            let mut out = vec![0.0f32; graph.num_nodes * total_out];
            for n in 0..graph.num_nodes {
                out[n * total_out..(n + 1) * total_out].copy_from_slice(&bias);
            }
            return DenseTensor::from_f32_slice(
                ctx,
                &[graph.num_nodes as i64, total_out as i64],
                &out,
            );
        }

        let mut logits = vec![0.0f32; e_cnt * self.num_heads];
        for e in 0..e_cnt {
            let u = graph.edge_src[e];
            let v = graph.edge_dst[e];
            for h in 0..self.num_heads {
                let off = h * self.out_head_dim;
                let mut score = 0.0f32;
                for d in 0..self.out_head_dim {
                    let sum = h_src[u * total_out + off + d] + h_dst[v * total_out + off + d];
                    score += a_vec[off + d] * leaky_relu(sum, self.neg_slope);
                }
                logits[e * self.num_heads + h] = score;
            }
        }
        let alpha = scatter_softmax(&logits, &graph.edge_dst, graph.num_nodes, self.num_heads)
            .map_err(tensor_err_to_compute)?;

        let mut msgs = vec![0.0f32; e_cnt * total_out];
        for e in 0..e_cnt {
            let u = graph.edge_src[e];
            for h in 0..self.num_heads {
                let w = alpha[e * self.num_heads + h];
                let off = h * self.out_head_dim;
                for d in 0..self.out_head_dim {
                    msgs[e * total_out + off + d] = w * h_src[u * total_out + off + d];
                }
            }
        }

        let msgs_t = Tensor::from_f32(ctx, &[e_cnt as i64, total_out as i64], &msgs)
            .map_err(tensor_err_to_compute)?;
        let agg = scatter_reduce(ctx, &msgs_t, &graph.edge_dst, graph.num_nodes, ScatterReduceOp::Sum)
            .map_err(tensor_err_to_compute)?;
        let mut out = agg.to_f32_vec(ctx).map_err(tensor_err_to_compute)?;
        for n in 0..graph.num_nodes {
            for j in 0..total_out {
                out[n * total_out + j] += bias[j];
            }
        }
        DenseTensor::from_f32_slice(ctx, &[graph.num_nodes as i64, total_out as i64], &out)
    }
}

impl Module for GatV2Conv {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.w_src.param_refs();
        p.extend(self.w_dst.param_refs());
        p.push(&self.attn_vec);
        p.push(&self.bias);
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.w_src.param_muts();
        p.extend(self.w_dst.param_muts());
        p.push(&mut self.attn_vec);
        p.push(&mut self.bias);
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.w_src.named_parameters(&join_param_path(prefix, "w_src"));
        p.extend(self.w_dst.named_parameters(&join_param_path(prefix, "w_dst")));
        p.push((join_param_path(prefix, "attn_vec"), &self.attn_vec));
        p.push((join_param_path(prefix, "bias"), &self.bias));
        p
    }
}

// ============================================================================
// 2. GraphSAGE (`GraphSageConv`)
// ============================================================================

/// Inductive GraphSAGE convolution (`W_self h_v + W_neigh AGG_{u in N(v)}(h_u)`) with optional L2 norm.
pub struct GraphSageConv {
    pub in_dim: usize,
    pub out_dim: usize,
    pub agg: ScatterReduceOp,
    pub l2_normalize: bool,
    pub w_self: Linear,
    pub w_neigh: Linear,
}

impl GraphSageConv {
    pub fn new(
        ctx: &ComputeContext,
        in_dim: usize,
        out_dim: usize,
        agg: ScatterReduceOp,
        l2_normalize: bool,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            in_dim,
            out_dim,
            agg,
            l2_normalize,
            w_self: Linear::new_with_bias(ctx, in_dim, out_dim, rng)?,
            w_neigh: Linear::new(ctx, in_dim, out_dim, rng)?,
        })
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let xh = x.to_vec::<f32>(ctx)?;
        let e_cnt = graph.edge_src.len();
        let mut src_rows = vec![0.0f32; e_cnt * self.in_dim];
        for (e, &u) in graph.edge_src.iter().enumerate() {
            src_rows[e * self.in_dim..(e + 1) * self.in_dim]
                .copy_from_slice(&xh[u * self.in_dim..(u + 1) * self.in_dim]);
        }
        let neigh_t = if e_cnt == 0 {
            DenseTensor::zeros_f32(ctx, &[graph.num_nodes as i64, self.in_dim as i64])?
        } else {
            let s_t = Tensor::from_f32(ctx, &[e_cnt as i64, self.in_dim as i64], &src_rows)
                .map_err(tensor_err_to_compute)?;
            let agg_t = scatter_reduce(ctx, &s_t, &graph.edge_dst, graph.num_nodes, self.agg)
                .map_err(tensor_err_to_compute)?;
            let agg_v = agg_t.to_f32_vec(ctx).map_err(tensor_err_to_compute)?;
            DenseTensor::from_f32_slice(
                ctx,
                &[graph.num_nodes as i64, self.in_dim as i64],
                &agg_v,
            )?
        };
        let self_out = self.w_self.forward_infer(ctx, x)?.to_vec::<f32>(ctx)?;
        let neigh_out = self.w_neigh.forward_infer(ctx, &neigh_t)?.to_vec::<f32>(ctx)?;
        let mut out = vec![0.0f32; graph.num_nodes * self.out_dim];
        for n in 0..graph.num_nodes {
            let mut norm_sq = 0.0f32;
            for j in 0..self.out_dim {
                let v = self_out[n * self.out_dim + j] + neigh_out[n * self.out_dim + j];
                out[n * self.out_dim + j] = v;
                norm_sq += v * v;
            }
            if self.l2_normalize {
                let inv = 1.0 / (norm_sq.sqrt().max(1e-8));
                for j in 0..self.out_dim {
                    out[n * self.out_dim + j] *= inv;
                }
            }
        }
        DenseTensor::from_f32_slice(ctx, &[graph.num_nodes as i64, self.out_dim as i64], &out)
    }
}

impl Module for GraphSageConv {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.w_self.param_refs();
        p.extend(self.w_neigh.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.w_self.param_muts();
        p.extend(self.w_neigh.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.w_self.named_parameters(&join_param_path(prefix, "w_self"));
        p.extend(self.w_neigh.named_parameters(&join_param_path(prefix, "w_neigh")));
        p
    }
}

// ============================================================================
// 3. GINConv (Xu et al., ICLR 2019 — 1-WL Optimal Graph Isomorphism Network)
// ============================================================================

/// Graph Isomorphism Network layer: `MLP((1 + eps) * h_v + sum_{u -> v} h_u)`.
pub struct GinConv {
    pub in_dim: usize,
    pub out_dim: usize,
    pub eps: DenseTensor,
    pub mlp_1: Linear,
    pub mlp_2: Linear,
}

impl GinConv {
    pub fn new(
        ctx: &ComputeContext,
        in_dim: usize,
        hidden_dim: usize,
        out_dim: usize,
        init_eps: f32,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            in_dim,
            out_dim,
            eps: DenseTensor::from_f32_slice(ctx, &[1], &[init_eps])?,
            mlp_1: Linear::new_with_bias(ctx, in_dim, hidden_dim, rng)?,
            mlp_2: Linear::new_with_bias(ctx, hidden_dim, out_dim, rng)?,
        })
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let xh = x.to_vec::<f32>(ctx)?;
        let eps = self.eps.to_vec::<f32>(ctx)?[0];
        let mut combined = vec![0.0f32; graph.num_nodes * self.in_dim];
        for i in 0..combined.len() {
            combined[i] = (1.0 + eps) * xh[i];
        }
        for (&u, &v) in graph.edge_src.iter().zip(graph.edge_dst.iter()) {
            for d in 0..self.in_dim {
                combined[v * self.in_dim + d] += xh[u * self.in_dim + d];
            }
        }
        let comb_t = DenseTensor::from_f32_slice(
            ctx,
            &[graph.num_nodes as i64, self.in_dim as i64],
            &combined,
        )?;
        let h1 = self.mlp_1.forward_infer(ctx, &comb_t)?.to_vec::<f32>(ctx)?;
        let h1_relu: Vec<f32> = h1.into_iter().map(|v| v.max(0.0)).collect();
        let h1_t = DenseTensor::from_f32_slice(
            ctx,
            &[graph.num_nodes as i64, (h1_relu.len() / graph.num_nodes) as i64],
            &h1_relu,
        )?;
        self.mlp_2.forward_infer(ctx, &h1_t)
    }
}

impl Module for GinConv {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = vec![&self.eps];
        p.extend(self.mlp_1.param_refs());
        p.extend(self.mlp_2.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = vec![&mut self.eps];
        p.extend(self.mlp_1.param_muts());
        p.extend(self.mlp_2.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = vec![(join_param_path(prefix, "eps"), &self.eps)];
        p.extend(self.mlp_1.named_parameters(&join_param_path(prefix, "mlp_1")));
        p.extend(self.mlp_2.named_parameters(&join_param_path(prefix, "mlp_2")));
        p
    }
}

// ============================================================================
// 4. Edge-Conditioned MPNN (`MpnnEdgeConv`) & Relational GCN (`RGcnConv`)
// ============================================================================

/// Message Passing Neural Network layer incorporating edge attributes:
/// `m_{u->v} = ReLU(W_msg [h_u || h_v || e_{uv}])`, `h'_v = W_upd [h_v || sum_{u->v} m_{u->v}]`.
pub struct MpnnEdgeConv {
    pub node_dim: usize,
    pub edge_dim: usize,
    pub out_dim: usize,
    pub msg_lin: Linear,
    pub upd_lin: Linear,
}

impl MpnnEdgeConv {
    pub fn new(
        ctx: &ComputeContext,
        node_dim: usize,
        edge_dim: usize,
        out_dim: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        Ok(Self {
            node_dim,
            edge_dim,
            out_dim,
            msg_lin: Linear::new_with_bias(ctx, 2 * node_dim + edge_dim, out_dim, rng)?,
            upd_lin: Linear::new_with_bias(ctx, node_dim + out_dim, out_dim, rng)?,
        })
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let xh = x.to_vec::<f32>(ctx)?;
        let e_cnt = graph.edge_src.len();
        let eh = match &graph.edge_attr {
            Some(ea) => ea.to_vec::<f32>(ctx)?,
            None => vec![0.0f32; e_cnt * self.edge_dim],
        };
        let cat_dim = 2 * self.node_dim + self.edge_dim;
        let mut agg = vec![0.0f32; graph.num_nodes * self.out_dim];
        if e_cnt > 0 {
            let mut cat = vec![0.0f32; e_cnt * cat_dim];
            for e in 0..e_cnt {
                let u = graph.edge_src[e];
                let v = graph.edge_dst[e];
                let dst = &mut cat[e * cat_dim..(e + 1) * cat_dim];
                dst[..self.node_dim].copy_from_slice(&xh[u * self.node_dim..(u + 1) * self.node_dim]);
                dst[self.node_dim..2 * self.node_dim]
                    .copy_from_slice(&xh[v * self.node_dim..(v + 1) * self.node_dim]);
                dst[2 * self.node_dim..]
                    .copy_from_slice(&eh[e * self.edge_dim..(e + 1) * self.edge_dim]);
            }
            let cat_t = DenseTensor::from_f32_slice(ctx, &[e_cnt as i64, cat_dim as i64], &cat)?;
            let msgs = self.msg_lin.forward_infer(ctx, &cat_t)?.to_vec::<f32>(ctx)?;
            for e in 0..e_cnt {
                let v = graph.edge_dst[e];
                for j in 0..self.out_dim {
                    agg[v * self.out_dim + j] += msgs[e * self.out_dim + j].max(0.0);
                }
            }
        }
        let upd_dim = self.node_dim + self.out_dim;
        let mut upd_in = vec![0.0f32; graph.num_nodes * upd_dim];
        for n in 0..graph.num_nodes {
            let row = &mut upd_in[n * upd_dim..(n + 1) * upd_dim];
            row[..self.node_dim].copy_from_slice(&xh[n * self.node_dim..(n + 1) * self.node_dim]);
            row[self.node_dim..].copy_from_slice(&agg[n * self.out_dim..(n + 1) * self.out_dim]);
        }
        let upd_t =
            DenseTensor::from_f32_slice(ctx, &[graph.num_nodes as i64, upd_dim as i64], &upd_in)?;
        self.upd_lin.forward_infer(ctx, &upd_t)
    }
}

impl Module for MpnnEdgeConv {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.msg_lin.param_refs();
        p.extend(self.upd_lin.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.msg_lin.param_muts();
        p.extend(self.upd_lin.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.msg_lin.named_parameters(&join_param_path(prefix, "msg_lin"));
        p.extend(self.upd_lin.named_parameters(&join_param_path(prefix, "upd_lin")));
        p
    }
}

/// Relational GCN (`RGcnConv`, Schlichtkrull et al. 2018) with basis decomposition:
/// `W_r = sum_{b=0}^{B-1} coeff[r, b] * V_b` for parameter-efficient heterogeneous graphs.
pub struct RGcnConv {
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_relations: usize,
    pub num_bases: usize,
    /// Basis matrices `[num_bases, in_dim, out_dim]`.
    pub bases: DenseTensor,
    /// Relation mixing coefficients `[num_relations, num_bases]`.
    pub rel_coeff: DenseTensor,
    pub root_lin: Linear,
}

impl RGcnConv {
    pub fn new(
        ctx: &ComputeContext,
        in_dim: usize,
        out_dim: usize,
        num_relations: usize,
        num_bases: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        let b_std = (1.0 / (in_dim as f32)).sqrt();
        let bases_v: Vec<f32> = (0..num_bases * in_dim * out_dim)
            .map(|_| rng.next_normal(b_std))
            .collect();
        let coeff_v: Vec<f32> = (0..num_relations * num_bases)
            .map(|_| rng.next_normal(1.0 / (num_bases as f32).sqrt()))
            .collect();
        Ok(Self {
            in_dim,
            out_dim,
            num_relations,
            num_bases,
            bases: DenseTensor::from_f32_slice(
                ctx,
                &[num_bases as i64, in_dim as i64, out_dim as i64],
                &bases_v,
            )?,
            rel_coeff: DenseTensor::from_f32_slice(
                ctx,
                &[num_relations as i64, num_bases as i64],
                &coeff_v,
            )?,
            root_lin: Linear::new_with_bias(ctx, in_dim, out_dim, rng)?,
        })
    }

    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let xh = x.to_vec::<f32>(ctx)?;
        let bases = self.bases.to_vec::<f32>(ctx)?;
        let coeff = self.rel_coeff.to_vec::<f32>(ctx)?;
        let mut out = self.root_lin.forward_infer(ctx, x)?.to_vec::<f32>(ctx)?;
        let e_cnt = graph.edge_src.len();
        let rels = match &graph.edge_type {
            Some(rt) => rt.as_slice(),
            None => &[],
        };

        // Precompute per-relation degree per destination node for normalization.
        let mut deg = vec![0usize; graph.num_nodes * self.num_relations];
        for e in 0..e_cnt {
            let r = if rels.is_empty() { 0 } else { rels[e] % self.num_relations };
            deg[graph.edge_dst[e] * self.num_relations + r] += 1;
        }

        // Basis projections: H_b = X @ V_b  ([N, out_dim] per basis b)
        let mut hb = vec![0.0f32; self.num_bases * graph.num_nodes * self.out_dim];
        for b in 0..self.num_bases {
            let v_off = b * self.in_dim * self.out_dim;
            let h_off = b * graph.num_nodes * self.out_dim;
            for n in 0..graph.num_nodes {
                for j in 0..self.out_dim {
                    let mut sum = 0.0f32;
                    for i in 0..self.in_dim {
                        sum += xh[n * self.in_dim + i] * bases[v_off + i * self.out_dim + j];
                    }
                    hb[h_off + n * self.out_dim + j] = sum;
                }
            }
        }

        for e in 0..e_cnt {
            let u = graph.edge_src[e];
            let v = graph.edge_dst[e];
            let r = if rels.is_empty() { 0 } else { rels[e] % self.num_relations };
            let norm = 1.0 / (deg[v * self.num_relations + r].max(1) as f32);
            for b in 0..self.num_bases {
                let c = coeff[r * self.num_bases + b] * norm;
                let h_row = (b * graph.num_nodes + u) * self.out_dim;
                for j in 0..self.out_dim {
                    out[v * self.out_dim + j] += c * hb[h_row + j];
                }
            }
        }

        DenseTensor::from_f32_slice(ctx, &[graph.num_nodes as i64, self.out_dim as i64], &out)
    }
}

impl Module for RGcnConv {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = vec![&self.bases, &self.rel_coeff];
        p.extend(self.root_lin.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = vec![&mut self.bases, &mut self.rel_coeff];
        p.extend(self.root_lin.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = vec![
            (join_param_path(prefix, "bases"), &self.bases),
            (join_param_path(prefix, "rel_coeff"), &self.rel_coeff),
        ];
        p.extend(self.root_lin.named_parameters(&join_param_path(prefix, "root_lin")));
        p
    }
}

// ============================================================================
// 5. Global Graph Pooling & GPS Graph Transformer Block (`PortModule`)
// ============================================================================

/// Graph-level readout pooling (`Sum`, `Mean`, `Max`) mapping `[N, D] -> [num_graphs, D]`.
pub struct GlobalGraphPool {
    pub op: ScatterReduceOp,
}

impl GlobalGraphPool {
    pub const fn new(op: ScatterReduceOp) -> Self {
        Self { op }
    }

    pub fn forward(
        &self,
        ctx: &ComputeContext,
        node_features: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let t = Tensor::from_dense(node_features.clone());
        let pooled = scatter_reduce(ctx, &t, &graph.node_graph_id, graph.num_graphs, self.op)
            .map_err(tensor_err_to_compute)?;
        Ok(pooled.as_dense().clone())
    }
}

impl Module for GlobalGraphPool {
    fn param_refs(&self) -> Vec<&DenseTensor> { Vec::new() }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> { Vec::new() }
    fn named_parameters(&self, _prefix: &str) -> Vec<(String, &DenseTensor)> { Vec::new() }
}

/// GPS Graph Transformer Block (Rampášek et al., NeurIPS 2022):
/// parallel Local MPNN (`GatV2Conv`) + Global Multi-Head Self-Attention + FFN + RMSNorm residuals.
pub struct GraphTransformerGpsBlock {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub local_gat: GatV2Conv,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub ffn_1: Linear,
    pub ffn_2: Linear,
    pub norm_1: RmsNorm,
    pub norm_2: RmsNorm,
}

impl GraphTransformerGpsBlock {
    pub fn new(
        ctx: &ComputeContext,
        hidden_size: usize,
        num_heads: usize,
        ffn_hidden: usize,
        rng: &mut SplitMix64,
    ) -> ComputeResult<Self> {
        if hidden_size == 0 || num_heads == 0 || hidden_size % num_heads != 0 {
            return Err(ComputeError::InvalidArgument(
                "GraphTransformerGpsBlock: hidden_size must be divisible by num_heads",
            ));
        }
        let hd = hidden_size / num_heads;
        Ok(Self {
            hidden_size,
            num_heads,
            local_gat: GatV2Conv::new(ctx, hidden_size, hd, num_heads, 0.2, rng)?,
            q_proj: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            k_proj: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            v_proj: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            o_proj: Linear::new(ctx, hidden_size, hidden_size, rng)?,
            ffn_1: Linear::new_with_bias(ctx, hidden_size, ffn_hidden, rng)?,
            ffn_2: Linear::new_with_bias(ctx, ffn_hidden, hidden_size, rng)?,
            norm_1: RmsNorm::new(ctx, hidden_size, 1e-6)?,
            norm_2: RmsNorm::new(ctx, hidden_size, 1e-6)?,
        })
    }

    pub fn forward_graph(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        self.forward_graph_with_overlay(ctx, x, graph, "", &NoopParamOverlay)
    }

    /// Device-resident GPS forward pass using L1 `sdpa`, `add`, `activation(Gelu)` and live [`ParamOverlay`].
    pub fn forward_graph_with_overlay(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<DenseTensor> {
        let n = graph.num_nodes;
        let d = self.hidden_size;
        let h = self.num_heads;
        let hd = d / h;

        let x_norm = self.norm_1.forward_infer_with_overlay(
            ctx,
            x,
            &join_param_path(prefix, "norm_1"),
            overlay,
        )?;
        let local = self.local_gat.forward_infer(ctx, &x_norm, graph)?;

        // Global full self-attention over graph nodes via L1 `sdpa` (zero host roundtrips!)
        let q = self.q_proj.forward_infer_with_overlay(
            ctx,
            &x_norm,
            &join_param_path(prefix, "q_proj"),
            overlay,
        )?;
        let k = self.k_proj.forward_infer_with_overlay(
            ctx,
            &x_norm,
            &join_param_path(prefix, "k_proj"),
            overlay,
        )?;
        let v = self.v_proj.forward_infer_with_overlay(
            ctx,
            &x_norm,
            &join_param_path(prefix, "v_proj"),
            overlay,
        )?;
        let qh = transpose_12(ctx, &q.reshape(&[1, n as i64, h as i64, hd as i64])?)?;
        let kh = transpose_12(ctx, &k.reshape(&[1, n as i64, h as i64, hd as i64])?)?;
        let vh = transpose_12(ctx, &v.reshape(&[1, n as i64, h as i64, hd as i64])?)?;
        let (attn_h, _) = sdpa(ctx, &qh, &kh, &vh, false)?;
        let attn_t = transpose_12(ctx, &attn_h)?.reshape(&[n as i64, d as i64])?;
        let global = self.o_proj.forward_infer_with_overlay(
            ctx,
            &attn_t,
            &join_param_path(prefix, "o_proj"),
            overlay,
        )?;

        let h1 = add(ctx, &add(ctx, x, &local)?, &global)?;
        let h1_n = self.norm_2.forward_infer_with_overlay(
            ctx,
            &h1,
            &join_param_path(prefix, "norm_2"),
            overlay,
        )?;
        let f1 = self.ffn_1.forward_infer_with_overlay(
            ctx,
            &h1_n,
            &join_param_path(prefix, "ffn_1"),
            overlay,
        )?;
        let f1_gelu = activation(ctx, &f1, ActivationOp::Gelu)?;
        let f2 = self.ffn_2.forward_infer_with_overlay(
            ctx,
            &f1_gelu,
            &join_param_path(prefix, "ffn_2"),
            overlay,
        )?;
        add(ctx, &h1, &f2)
    }
}

impl Module for GraphTransformerGpsBlock {
    fn param_refs(&self) -> Vec<&DenseTensor> {
        let mut p = self.local_gat.param_refs();
        p.extend(self.q_proj.param_refs());
        p.extend(self.k_proj.param_refs());
        p.extend(self.v_proj.param_refs());
        p.extend(self.o_proj.param_refs());
        p.extend(self.ffn_1.param_refs());
        p.extend(self.ffn_2.param_refs());
        p.extend(self.norm_1.param_refs());
        p.extend(self.norm_2.param_refs());
        p
    }
    fn param_muts(&mut self) -> Vec<&mut DenseTensor> {
        let mut p = self.local_gat.param_muts();
        p.extend(self.q_proj.param_muts());
        p.extend(self.k_proj.param_muts());
        p.extend(self.v_proj.param_muts());
        p.extend(self.o_proj.param_muts());
        p.extend(self.ffn_1.param_muts());
        p.extend(self.ffn_2.param_muts());
        p.extend(self.norm_1.param_muts());
        p.extend(self.norm_2.param_muts());
        p
    }
    fn named_parameters(&self, prefix: &str) -> Vec<(String, &DenseTensor)> {
        let mut p = self.local_gat.named_parameters(&join_param_path(prefix, "local_gat"));
        p.extend(self.q_proj.named_parameters(&join_param_path(prefix, "q_proj")));
        p.extend(self.k_proj.named_parameters(&join_param_path(prefix, "k_proj")));
        p.extend(self.v_proj.named_parameters(&join_param_path(prefix, "v_proj")));
        p.extend(self.o_proj.named_parameters(&join_param_path(prefix, "o_proj")));
        p.extend(self.ffn_1.named_parameters(&join_param_path(prefix, "ffn_1")));
        p.extend(self.ffn_2.named_parameters(&join_param_path(prefix, "ffn_2")));
        p.extend(self.norm_1.named_parameters(&join_param_path(prefix, "norm_1")));
        p.extend(self.norm_2.named_parameters(&join_param_path(prefix, "norm_2")));
        p
    }
}

impl PortModule for GraphTransformerGpsBlock {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }
    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }
    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> ComputeResult<TensorPacket> {
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }
    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> ComputeResult<TensorPacket> {
        let x = inputs.require(TensorPacket::PORT_INPUT)?;
        let n = x.dims()[0];
        let mut src = Vec::with_capacity(n * 2);
        let mut dst = Vec::with_capacity(n * 2);
        for i in 0..n {
            src.push(i);
            dst.push(i);
            if i + 1 < n {
                src.push(i);
                dst.push(i + 1);
                src.push(i + 1);
                dst.push(i);
            }
        }
        let g = GraphBatch::homogeneous(n, src, dst)?;
        let y = self.forward_graph_with_overlay(ctx, x, &g, prefix, overlay)?;
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, y))
    }
}
