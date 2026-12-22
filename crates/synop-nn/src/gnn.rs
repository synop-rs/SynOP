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
    activation, add, binary_broadcast, cat_dim, index_select, matmul, mul, permute_nd,
    scatter_add_dim, sdpa, sum_dim, transpose_12, unary_math, ActivationOp, BinaryBroadcastOp,
    ComputeContext, ComputeError, ComputeResult, DenseTensor, UnaryMathOp,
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
        let h_src = self.w_src.forward_infer(ctx, x)?;
        let h_dst = self.w_dst.forward_infer(ctx, x)?;

        let e_cnt = graph.edge_src.len();
        if e_cnt == 0 {
            let zeros = DenseTensor::zeros_f32(ctx, &[graph.num_nodes as i64, total_out as i64])?;
            return binary_broadcast(ctx, &zeros, &self.bias, BinaryBroadcastOp::Add);
        }

        let src_u32: Vec<u32> = graph.edge_src.iter().map(|&v| v as u32).collect();
        let dst_u32: Vec<u32> = graph.edge_dst.iter().map(|&v| v as u32).collect();
        let src_idx = DenseTensor::from_u32_slice(ctx, &[e_cnt as i64], &src_u32)?;
        let dst_idx = DenseTensor::from_u32_slice(ctx, &[e_cnt as i64], &dst_u32)?;

        // Device-resident edge attention logits: sum_d a_{h,d} * LeakyReLU(h_src[u] + h_dst[v])
        let hu = index_select(ctx, &h_src, 0, &src_idx)?;
        let hv = index_select(ctx, &h_dst, 0, &dst_idx)?;
        let sum_uv = add(ctx, &hu, &hv)?;
        let act_uv = activation(ctx, &sum_uv, ActivationOp::LeakyRelu(self.neg_slope))?
            .reshape(&[e_cnt as i64, self.num_heads as i64, self.out_head_dim as i64])?;
        let a_3d = self
            .attn_vec
            .reshape(&[1, self.num_heads as i64, self.out_head_dim as i64])?;
        let weighted = binary_broadcast(ctx, &act_uv, &a_3d, BinaryBroadcastOp::Mul)?;
        let logits_t = sum_dim(ctx, &weighted, 2, false)?;
        let logits = logits_t.to_f32_vec(ctx)?;

        let alpha = scatter_softmax(&logits, &graph.edge_dst, graph.num_nodes, self.num_heads)
            .map_err(tensor_err_to_compute)?;
        let alpha_t = DenseTensor::from_f32_slice(
            ctx,
            &[e_cnt as i64, self.num_heads as i64, 1],
            &alpha,
        )?;
        let hu_3d = hu.reshape(&[e_cnt as i64, self.num_heads as i64, self.out_head_dim as i64])?;
        let msgs = binary_broadcast(ctx, &hu_3d, &alpha_t, BinaryBroadcastOp::Mul)?
            .reshape(&[e_cnt as i64, total_out as i64])?;

        // Device-resident scatter-add over destination nodes + bias broadcast
        let mut dst_2d = Vec::with_capacity(e_cnt * total_out);
        for &v in &dst_u32 {
            dst_2d.extend(std::iter::repeat_n(v, total_out));
        }
        let dst_2d_t =
            DenseTensor::from_u32_slice(ctx, &[e_cnt as i64, total_out as i64], &dst_2d)?;
        let agg = scatter_add_dim(
            ctx,
            &[graph.num_nodes as i64, total_out as i64],
            0,
            &dst_2d_t,
            &msgs,
        )?;
        binary_broadcast(ctx, &agg, &self.bias, BinaryBroadcastOp::Add)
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
        let e_cnt = graph.edge_src.len();
        let neigh_t = if e_cnt == 0 {
            DenseTensor::zeros_f32(ctx, &[graph.num_nodes as i64, self.in_dim as i64])?
        } else {
            let src_u32: Vec<u32> = graph.edge_src.iter().map(|&v| v as u32).collect();
            let src_idx = DenseTensor::from_u32_slice(ctx, &[e_cnt as i64], &src_u32)?;
            let src_feats = index_select(ctx, x, 0, &src_idx)?;
            match self.agg {
                ScatterReduceOp::Sum | ScatterReduceOp::Mean => {
                    let mut dst_2d = Vec::with_capacity(e_cnt * self.in_dim);
                    for &v in &graph.edge_dst {
                        dst_2d.extend(std::iter::repeat_n(v as u32, self.in_dim));
                    }
                    let dst_2d_t = DenseTensor::from_u32_slice(
                        ctx,
                        &[e_cnt as i64, self.in_dim as i64],
                        &dst_2d,
                    )?;
                    let sum_t = scatter_add_dim(
                        ctx,
                        &[graph.num_nodes as i64, self.in_dim as i64],
                        0,
                        &dst_2d_t,
                        &src_feats,
                    )?;
                    if matches!(self.agg, ScatterReduceOp::Mean) {
                        let mut deg = vec![0.0f32; graph.num_nodes];
                        for &v in &graph.edge_dst {
                            deg[v] += 1.0;
                        }
                        for d in deg.iter_mut() {
                            if *d < 1.0 {
                                *d = 1.0;
                            }
                        }
                        let deg_t =
                            DenseTensor::from_f32_slice(ctx, &[graph.num_nodes as i64, 1], &deg)?;
                        binary_broadcast(ctx, &sum_t, &deg_t, BinaryBroadcastOp::Div)?
                    } else {
                        sum_t
                    }
                }
                _ => {
                    let src_v = src_feats.to_f32_vec(ctx)?;
                    let s_t = Tensor::from_f32(ctx, &[e_cnt as i64, self.in_dim as i64], &src_v)
                        .map_err(tensor_err_to_compute)?;
                    let agg_t = scatter_reduce(ctx, &s_t, &graph.edge_dst, graph.num_nodes, self.agg)
                        .map_err(tensor_err_to_compute)?;
                    let agg_v = agg_t.to_f32_vec(ctx).map_err(tensor_err_to_compute)?;
                    DenseTensor::from_f32_slice(
                        ctx,
                        &[graph.num_nodes as i64, self.in_dim as i64],
                        &agg_v,
                    )?
                }
            }
        };
        let self_out = self.w_self.forward_infer(ctx, x)?;
        let neigh_out = self.w_neigh.forward_infer(ctx, &neigh_t)?;
        let out = add(ctx, &self_out, &neigh_out)?;
        if self.l2_normalize {
            let sq = mul(ctx, &out, &out)?;
            let norm_sq = sum_dim(ctx, &sq, 1, true)?;
            let eps_sq = DenseTensor::from_f32_slice(ctx, &[1, 1], &[1e-16f32])?;
            let safe_sq = binary_broadcast(ctx, &norm_sq, &eps_sq, BinaryBroadcastOp::Max)?;
            let inv = unary_math(ctx, &safe_sq, UnaryMathOp::Rsqrt)?;
            binary_broadcast(ctx, &out, &inv, BinaryBroadcastOp::Mul)
        } else {
            Ok(out)
        }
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

    /// 100% device-resident GINConv (zero D2H).
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let one = DenseTensor::from_f32_slice(ctx, &[1], &[1.0f32])?;
        let one_plus_eps = binary_broadcast(ctx, &self.eps, &one, BinaryBroadcastOp::Add)?;
        let self_scaled = binary_broadcast(ctx, x, &one_plus_eps, BinaryBroadcastOp::Mul)?;
        let e_cnt = graph.edge_src.len();
        let comb_t = if e_cnt > 0 {
            let src_u32: Vec<u32> = graph.edge_src.iter().map(|&v| v as u32).collect();
            let src_idx = DenseTensor::from_u32_slice(ctx, &[e_cnt as i64], &src_u32)?;
            let src_feats = index_select(ctx, x, 0, &src_idx)?;
            let mut dst_2d = Vec::with_capacity(e_cnt * self.in_dim);
            for &v in &graph.edge_dst {
                dst_2d.extend(std::iter::repeat_n(v as u32, self.in_dim));
            }
            let dst_2d_t =
                DenseTensor::from_u32_slice(ctx, &[e_cnt as i64, self.in_dim as i64], &dst_2d)?;
            let neigh = scatter_add_dim(
                ctx,
                &[graph.num_nodes as i64, self.in_dim as i64],
                0,
                &dst_2d_t,
                &src_feats,
            )?;
            add(ctx, &self_scaled, &neigh)?
        } else {
            self_scaled
        };
        let h1 = self.mlp_1.forward_infer(ctx, &comb_t)?;
        let h1_relu = activation(ctx, &h1, ActivationOp::Relu)?;
        self.mlp_2.forward_infer(ctx, &h1_relu)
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

    /// 100% device-resident MPNN Edge Convolution (zero D2H).
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let e_cnt = graph.edge_src.len();
        let agg = if e_cnt > 0 {
            let src_u32: Vec<u32> = graph.edge_src.iter().map(|&v| v as u32).collect();
            let dst_u32: Vec<u32> = graph.edge_dst.iter().map(|&v| v as u32).collect();
            let src_idx = DenseTensor::from_u32_slice(ctx, &[e_cnt as i64], &src_u32)?;
            let dst_idx = DenseTensor::from_u32_slice(ctx, &[e_cnt as i64], &dst_u32)?;
            let hu = index_select(ctx, x, 0, &src_idx)?;
            let hv = index_select(ctx, x, 0, &dst_idx)?;
            let ea = match &graph.edge_attr {
                Some(t) => t.clone(),
                None => DenseTensor::zeros_f32(ctx, &[e_cnt as i64, self.edge_dim as i64])?,
            };
            let cat_t = cat_dim(ctx, &[&hu, &hv, &ea], 1)?;
            let msgs = activation(ctx, &self.msg_lin.forward_infer(ctx, &cat_t)?, ActivationOp::Relu)?;
            let mut dst_2d = Vec::with_capacity(e_cnt * self.out_dim);
            for &v in &dst_u32 {
                dst_2d.extend(std::iter::repeat_n(v, self.out_dim));
            }
            let dst_2d_t =
                DenseTensor::from_u32_slice(ctx, &[e_cnt as i64, self.out_dim as i64], &dst_2d)?;
            scatter_add_dim(
                ctx,
                &[graph.num_nodes as i64, self.out_dim as i64],
                0,
                &dst_2d_t,
                &msgs,
            )?
        } else {
            DenseTensor::zeros_f32(ctx, &[graph.num_nodes as i64, self.out_dim as i64])?
        };
        let upd_t = cat_dim(ctx, &[x, &agg], 1)?;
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

    /// 100% device-resident Relational GCN with basis decomposition (zero D2H).
    pub fn forward_infer(
        &self,
        ctx: &ComputeContext,
        x: &DenseTensor,
        graph: &GraphBatch,
    ) -> ComputeResult<DenseTensor> {
        let root_out = self.root_lin.forward_infer(ctx, x)?;
        let e_cnt = graph.edge_src.len();
        if e_cnt == 0 {
            return Ok(root_out);
        }
        let rels = match &graph.edge_type {
            Some(rt) => rt.as_slice(),
            None => &[],
        };

        // Precompute per-relation degree per destination node (pure graph metadata, zero D2H)
        let mut deg = vec![0usize; graph.num_nodes * self.num_relations];
        let mut edge_rel_u32 = Vec::with_capacity(e_cnt);
        for e in 0..e_cnt {
            let r = if rels.is_empty() { 0 } else { rels[e] % self.num_relations };
            deg[graph.edge_dst[e] * self.num_relations + r] += 1;
            edge_rel_u32.push(r as u32);
        }
        let mut edge_norm = Vec::with_capacity(e_cnt);
        for e in 0..e_cnt {
            let r = edge_rel_u32[e] as usize;
            edge_norm.push(1.0 / (deg[graph.edge_dst[e] * self.num_relations + r].max(1) as f32));
        }

        // Device-resident basis projections: X [N, in_dim] @ bases_2d [in_dim, B * out_dim] -> [N, B * out_dim]
        let bases_2d = permute_nd(ctx, &self.bases, &[1, 0, 2])?
            .reshape(&[self.in_dim as i64, (self.num_bases * self.out_dim) as i64])?;
        let hb_all = matmul(ctx, x, &bases_2d, false)?;

        let src_u32: Vec<u32> = graph.edge_src.iter().map(|&v| v as u32).collect();
        let src_idx = DenseTensor::from_u32_slice(ctx, &[e_cnt as i64], &src_u32)?;
        let rel_idx = DenseTensor::from_u32_slice(ctx, &[e_cnt as i64], &edge_rel_u32)?;

        // Gather source basis features [E, B, out_dim] and relation coefficients [E, B, 1]
        let hb_e = index_select(ctx, &hb_all, 0, &src_idx)?
            .reshape(&[e_cnt as i64, self.num_bases as i64, self.out_dim as i64])?;
        let coeff_e = index_select(ctx, &self.rel_coeff, 0, &rel_idx)?
            .reshape(&[e_cnt as i64, self.num_bases as i64, 1])?;
        let norm_e = DenseTensor::from_f32_slice(ctx, &[e_cnt as i64, 1, 1], &edge_norm)?;
        let scaled_coeff = binary_broadcast(ctx, &coeff_e, &norm_e, BinaryBroadcastOp::Mul)?;
        let weighted_b = binary_broadcast(ctx, &hb_e, &scaled_coeff, BinaryBroadcastOp::Mul)?;
        let edge_msgs = sum_dim(ctx, &weighted_b, 1, false)?; // [E, out_dim]

        let mut dst_2d = Vec::with_capacity(e_cnt * self.out_dim);
        for &v in &graph.edge_dst {
            dst_2d.extend(std::iter::repeat_n(v as u32, self.out_dim));
        }
        let dst_2d_t =
            DenseTensor::from_u32_slice(ctx, &[e_cnt as i64, self.out_dim as i64], &dst_2d)?;
        let rel_agg = scatter_add_dim(
            ctx,
            &[graph.num_nodes as i64, self.out_dim as i64],
            0,
            &dst_2d_t,
            &edge_msgs,
        )?;
        add(ctx, &root_out, &rel_agg)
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
