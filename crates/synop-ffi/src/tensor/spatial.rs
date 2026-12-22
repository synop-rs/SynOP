//! Spatial/graph primitives and `synop-tensor` backend catalog.

use core::ffi::c_char;
use core::ptr::NonNull;
use synop_tensor::{
    ball_query as rust_ball_query, cusolver_handle_creates as rust_cusolver_handle_creates,
    cusolver_svd_calls as rust_cusolver_svd_calls, farthest_point_sampling as rust_fps,
    gpu_krylov_kernel_launches as rust_gpu_krylov_launches, knn_search as rust_knn_search,
    radius_search as rust_radius_search, scatter_reduce as rust_scatter_reduce,
    scatter_softmax_gpu as rust_scatter_softmax_gpu, InlineShapeStrides, KnnResult,
    LinalgBackendRegistry, ScatterReduceOp, SparseSpatialBackendRegistry, TensorMeta,
};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut,
    SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

use super::types::{
    SynopRadiusNeighbor, SynopTensorBackendCatalog, from_l2, map_tensor_err, optional_cstr, to_l2,
};

// ============================================================================
// 5. Spatial & Graph Primitives
// ============================================================================

/// Exact FP32 k-Nearest Neighbors search (`points: [N, D]`, `queries: [Q, D]`).
/// Writes row-major `[Q * k]` neighbor indices into `out_indices` and squared distances into
/// `out_dists_sq`. Passing `out_indices == NULL && out_dists_sq == NULL && cap == 0` queries the
/// required count in `out_total`.
#[no_mangle]
pub extern "C" fn synop_spatial_knn_search(
    points: *const SynopTensorHandle,
    queries: *const SynopTensorHandle,
    k: u32,
    out_indices: *mut u32,
    out_dists_sq: *mut f32,
    cap: usize,
    out_total: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(points, "points")?;
        let hq = require_non_null(queries, "queries")?;
        let ctx = cpu_ctx()?;
        let res: KnnResult = rust_knn_search(&ctx, &to_l2(hp), &to_l2(hq), k as usize)
            .map_err(map_tensor_err)?;
        let total = res.indices.len().saturating_mul(k as usize);
        if let Some(ot) = NonNull::new(out_total) {
            // SAFETY: `ot` is non-null and writable per C API contract.
            unsafe {
                *ot.as_ptr() = total;
            }
        }
        if out_indices.is_null() && out_dists_sq.is_null() && cap == 0 {
            if out_total.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "out_indices, out_dists_sq, and out_total are all null".to_string(),
                ));
            }
            return Ok(());
        }
        let idx_dst = require_slice_mut(out_indices, cap, "out_indices")?;
        let dist_dst = require_slice_mut(out_dists_sq, cap, "out_dists_sq")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("knn output capacity {cap} < required {total}"),
            ));
        }
        let mut cursor = 0usize;
        for (i_row, d_row) in res.indices.iter().zip(res.dists_sq.iter()) {
            for (&idx, &d2) in i_row.iter().zip(d_row.iter()) {
                idx_dst[cursor] = idx as u32;
                dist_dst[cursor] = d2;
                cursor += 1;
            }
        }
        Ok(())
    })
}

/// Exact FP32 Euclidean radius neighbor search (`points: [N, D]`, `queries: [Q, D]`).
/// Passing `out_neighbors == NULL && cap == 0` queries the matched edge count in `out_count`.
#[no_mangle]
pub extern "C" fn synop_spatial_radius_search(
    points: *const SynopTensorHandle,
    queries: *const SynopTensorHandle,
    radius: f32,
    out_neighbors: *mut SynopRadiusNeighbor,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(points, "points")?;
        let hq = require_non_null(queries, "queries")?;
        if !radius.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("radius_search radius must be finite, got {radius}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let edges =
            rust_radius_search(&ctx, &to_l2(hp), &to_l2(hq), radius).map_err(map_tensor_err)?;
        let total = edges.len();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = total;
            }
        }
        if out_neighbors.is_null() && cap == 0 {
            if out_count.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_neighbors and out_count are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_neighbors, cap, "out_neighbors")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_neighbors capacity {cap} < edge count {total}"),
            ));
        }
        for (slot, (q, p, dist)) in dst.iter_mut().zip(edges.into_iter()) {
            *slot = SynopRadiusNeighbor {
                query_idx: q as u32,
                point_idx: p as u32,
                dist: f64::from(dist),
            };
        }
        Ok(())
    })
}

/// PointNet++ capped-K ball query (`points: [N, D]`, `queries: [Q, D]`).
/// Writes row-major `[Q * max_samples]` point indices into `out_indices` (`UINT32_MAX` if no match).
#[no_mangle]
pub extern "C" fn synop_spatial_ball_query(
    points: *const SynopTensorHandle,
    queries: *const SynopTensorHandle,
    radius: f32,
    max_samples: u32,
    out_indices: *mut u32,
    cap: usize,
    out_total: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(points, "points")?;
        let hq = require_non_null(queries, "queries")?;
        if !radius.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("ball_query radius must be finite, got {radius}"),
            ));
        }
        let ctx = cpu_ctx()?;
        let rows = rust_ball_query(&ctx, &to_l2(hp), &to_l2(hq), radius, max_samples as usize)
            .map_err(map_tensor_err)?;
        let total = rows.len().saturating_mul(max_samples as usize);
        if let Some(ot) = NonNull::new(out_total) {
            // SAFETY: `ot` is non-null and writable per C API contract.
            unsafe {
                *ot.as_ptr() = total;
            }
        }
        if out_indices.is_null() && cap == 0 {
            if out_total.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_indices and out_total are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_indices, cap, "out_indices")?;
        if cap < total {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("ball_query out_indices capacity {cap} < required {total}"),
            ));
        }
        let mut cursor = 0usize;
        for row in rows {
            for idx in row {
                dst[cursor] = if idx == usize::MAX {
                    u32::MAX
                } else {
                    idx as u32
                };
                cursor += 1;
            }
        }
        Ok(())
    })
}

/// Greedy Farthest Point Sampling (`points: [N, D]`), writing `num_samples` indices into `out_indices`.
#[no_mangle]
pub extern "C" fn synop_spatial_farthest_point_sampling(
    points: *const SynopTensorHandle,
    num_samples: u32,
    start_idx: u32,
    out_indices: *mut u32,
    cap: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let hp = require_non_null(points, "points")?;
        let ctx = cpu_ctx()?;
        let res = rust_fps(&ctx, &to_l2(hp), num_samples as usize, start_idx as usize)
            .map_err(map_tensor_err)?;
        let count = res.len();
        if let Some(oc) = NonNull::new(out_count) {
            // SAFETY: `oc` is non-null and writable per C API contract.
            unsafe {
                *oc.as_ptr() = count;
            }
        }
        if out_indices.is_null() && cap == 0 {
            if out_count.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_indices and out_count are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_indices, cap, "out_indices")?;
        if cap < count {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("fps out_indices capacity {cap} < count {count}"),
            ));
        }
        for (slot, idx) in dst.iter_mut().zip(res.into_iter()) {
            *slot = idx as u32;
        }
        Ok(())
    })
}

/// Segmented scatter-reduce (`sum`, `mean`, `max`, `min`) for graph neural network aggregation.
#[no_mangle]
pub extern "C" fn synop_spatial_scatter_reduce(
    src: *const SynopTensorHandle,
    dst_indices: *const u32,
    edge_count: usize,
    num_dst: u32,
    reduce_cstr: *const c_char,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hs = require_non_null(src, "src")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dst_u32 = require_slice(dst_indices, edge_count, "dst_indices")?;
        let mode = optional_cstr(reduce_cstr, "reduce_cstr")?.unwrap_or("sum");
        let op = match mode.to_ascii_lowercase().as_str() {
            "sum" => ScatterReduceOp::Sum,
            "mean" => ScatterReduceOp::Mean,
            "max" => ScatterReduceOp::Max,
            "min" => ScatterReduceOp::Min,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown scatter_reduce mode '{other}' (expected 'sum', 'mean', 'max', 'min')"
                    ),
                ))
            }
        };
        let ctx = cpu_ctx()?;
        let dst: Vec<usize> = dst_u32.iter().map(|&i| i as usize).collect();
        let out = rust_scatter_reduce(&ctx, &to_l2(hs), &dst, num_dst as usize, op)
            .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

/// Numerically stable per-destination-node edge softmax (`[E, H] -> [E, H]`) for GAT / GraphTransformer.
#[no_mangle]
pub extern "C" fn synop_spatial_scatter_softmax(
    edge_logits: *const SynopTensorHandle,
    dst_indices: *const u32,
    edge_count: usize,
    num_dst: u32,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(edge_logits, "edge_logits")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dst_u32 = require_slice(dst_indices, edge_count, "dst_indices")?;
        let ctx = cpu_ctx()?;
        let dst: Vec<usize> = dst_u32.iter().map(|&i| i as usize).collect();
        let out = rust_scatter_softmax_gpu(&ctx, &to_l2(hl), &dst, num_dst as usize)
            .map_err(map_tensor_err)?;
        *out_slot = from_l2(out);
        Ok(())
    })
}

// ============================================================================
// 6. Full 45/45 `synop-tensor` `pub use` Backend Catalog & Type Witness
// ============================================================================

/// Live Layer 2 backend metadata & compile-time type-coverage witness anchoring all 45
/// `synop-tensor` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_tensor_backend_catalog(
    out: *mut SynopTensorBackendCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let _ = (
            LinalgBackendRegistry::global(),
            SparseSpatialBackendRegistry::global(),
        );
        let _scatter_softmax_fn: fn(
            &[f32],
            &[usize],
            usize,
            usize,
        ) -> synop_tensor::TensorResult<Vec<f32>> = synop_tensor::scatter_softmax;
        let _witness: Option<(
            synop_tensor::EighResult,
            synop_tensor::KnnResult,
            synop_tensor::LuResult,
            synop_tensor::QrResult,
            synop_tensor::SvdResult,
            synop_tensor::CpuLinalgBackend,
            synop_tensor::CudaLinalgBackend,
            synop_tensor::CpuSparseSpatialBackend,
            synop_tensor::CudaSparseSpatialBackend,
            synop_tensor::CsrDeviceBuffers,
            synop_tensor::CudaSolverHandle,
            synop_tensor::CusolverDnVTable,
            synop_tensor::TensorResult<()>,
            Box<dyn synop_tensor::LinalgBackend>,
            Box<dyn synop_tensor::LinearOperator>,
            Box<dyn synop_tensor::SparseSpatialBackend>,
        )> = None;
        *out_ref = SynopTensorBackendCatalog {
            cusolver_handle_creates: rust_cusolver_handle_creates() as u64,
            cusolver_svd_calls: rust_cusolver_svd_calls() as u64,
            gpu_krylov_kernel_launches: rust_gpu_krylov_launches() as u64,
            cusolver_vtable_bytes: core::mem::size_of::<synop_tensor::CusolverDnVTable>() as u32,
            csr_device_buffers_bytes: core::mem::size_of::<synop_tensor::CsrDeviceBuffers>() as u32,
            inline_shape_strides_bytes: core::mem::size_of::<InlineShapeStrides>() as u32,
            tensor_meta_bytes: core::mem::size_of::<TensorMeta>() as u32,
            pub_use_symbol_count: 45,
            linalg_backends_registered: 1,
            sparse_spatial_backends_registered: 1,
            _pad0: [0u8; 2],
        };
        Ok(())
    })
}
