use core::ptr::NonNull;
use synop_nn::{
    GatV2Conv, GcnConv, GinConv, GlobalGraphPool, GraphBatch, GraphSageConv,
    GraphTransformerGpsBlock, MpnnEdgeConv, RGcnConv, SplitMix64,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SynopStatus, ffi_guard, map_compute_err, require_non_null, require_non_null_mut,
    require_slice,
};

use super::handles::{
    GraphLayerInner, SynopNnGcnConvHandle, SynopNnGraphBatchHandle, SynopNnGraphLayerHandle,
};
use super::types::decode_scatter_reduce;

// ============================================================================
// 8. Graph Neural Networks (GNN)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_graph_batch_new(
    num_nodes: usize,
    edge_src: *const u32,
    edge_dst: *const u32,
    num_edges: usize,
    node_graph_id: *const u32,
    num_graphs: usize,
    out_handle: *mut *mut SynopNnGraphBatchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let src = require_slice(edge_src, num_edges, "edge_src")?;
        let dst = require_slice(edge_dst, num_edges, "edge_dst")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ngid = if node_graph_id.is_null() {
            vec![0usize; num_nodes]
        } else {
            require_slice(node_graph_id, num_nodes, "node_graph_id")?
                .iter()
                .map(|&v| v as usize)
                .collect()
        };
        let batch = GraphBatch {
            num_nodes,
            edge_src: src.iter().map(|&v| v as usize).collect(),
            edge_dst: dst.iter().map(|&v| v as usize).collect(),
            edge_attr: None,
            edge_type: None,
            node_graph_id: ngid,
            num_graphs: num_graphs.max(1),
        };
        *out_slot = SynopNnGraphBatchHandle::into_raw(batch);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_batch_counts(
    handle: *const SynopNnGraphBatchHandle,
    out_num_nodes: *mut usize,
    out_num_edges: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        if let Some(on) = NonNull::new(out_num_nodes) {
            // SAFETY: `on` is non-null and writable.
            unsafe {
                *on.as_ptr() = h.inner.num_nodes;
            }
        }
        if let Some(oe) = NonNull::new(out_num_edges) {
            // SAFETY: `oe` is non-null and writable.
            unsafe {
                *oe.as_ptr() = h.inner.edge_src.len();
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_batch_set_edge_attr(
    handle: *mut SynopNnGraphBatchHandle,
    edge_attr: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let ha = require_non_null(edge_attr, "edge_attr")?;
        h.inner.edge_attr = Some(ha.as_dense().clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_batch_set_edge_type(
    handle: *mut SynopNnGraphBatchHandle,
    edge_type: *const u32,
    num_edges: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let et = require_slice(edge_type, num_edges, "edge_type")?;
        h.inner.edge_type = Some(et.iter().map(|&v| v as usize).collect());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_gcn_conv_new(
    in_features: usize,
    out_features: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGcnConvHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let gcn = GcnConv::new(&ctx, in_features, out_features, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnGcnConvHandle::into_raw(gcn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_gcn_conv_forward(
    handle: *const SynopNnGcnConvHandle,
    x: *const SynopTensorHandle,
    edge_src: *const SynopTensorHandle,
    edge_dst: *const SynopTensorHandle,
    edge_weight: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hs = require_non_null(edge_src, "edge_src")?;
        let hd = require_non_null(edge_dst, "edge_dst")?;
        let hw = require_non_null(edge_weight, "edge_weight")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward_infer(
                &ctx,
                hx.as_dense(),
                hs.as_dense(),
                hd.as_dense(),
                hw.as_dense(),
            )
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_gatv2_new(
    in_dim: usize,
    out_head_dim: usize,
    num_heads: usize,
    neg_slope: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = GatV2Conv::new(&ctx, in_dim, out_head_dim, num_heads, neg_slope, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::GatV2(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_sage_new(
    in_dim: usize,
    out_dim: usize,
    agg_tag: u32,
    l2_normalize: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let agg = decode_scatter_reduce(agg_tag)?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = GraphSageConv::new(&ctx, in_dim, out_dim, agg, l2_normalize, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::GraphSage(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_gin_new(
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    init_eps: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = GinConv::new(&ctx, in_dim, hidden_dim, out_dim, init_eps, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::Gin(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_mpnn_edge_new(
    node_dim: usize,
    edge_dim: usize,
    out_dim: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = MpnnEdgeConv::new(&ctx, node_dim, edge_dim, out_dim, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::MpnnEdge(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_rgcn_new(
    in_dim: usize,
    out_dim: usize,
    num_relations: usize,
    num_bases: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = RGcnConv::new(&ctx, in_dim, out_dim, num_relations, num_bases, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::RGcn(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_global_pool_new(
    op_tag: u32,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let op = decode_scatter_reduce(op_tag)?;
        *out_slot =
            SynopNnGraphLayerHandle::into_raw(GraphLayerInner::GlobalPool(GlobalGraphPool::new(op)));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_gps_block_new(
    hidden_size: usize,
    num_heads: usize,
    ffn_hidden: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnGraphLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let l = GraphTransformerGpsBlock::new(&ctx, hidden_size, num_heads, ffn_hidden, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnGraphLayerHandle::into_raw(GraphLayerInner::GpsBlock(l));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_graph_layer_forward(
    handle: *const SynopNnGraphLayerHandle,
    x: *const SynopTensorHandle,
    graph: *const SynopNnGraphBatchHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hg = require_non_null(graph, "graph")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = match &h.inner {
            GraphLayerInner::GatV2(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::GraphSage(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::Gin(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::MpnnEdge(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::RGcn(l) => l.forward_infer(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::GlobalPool(l) => l.forward(&ctx, hx.as_dense(), &hg.inner),
            GraphLayerInner::GpsBlock(l) => l.forward_graph(&ctx, hx.as_dense(), &hg.inner),
        }
        .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

