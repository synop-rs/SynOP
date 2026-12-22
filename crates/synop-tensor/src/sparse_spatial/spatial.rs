use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, DeviceKind, KernelArgs, KernelSpec, LaunchGrid};

use crate::meta::{Tensor, TensorError, TensorResult};

use super::backend::{SparseSpatialBackendRegistry, L2_SPARSE_GRAPH_CUDA_SRC};

// ============================================================================
// Exact FP32 Spatial Neighbor Graphs via SparseSpatialBackendRegistry (GATE-07)
// ============================================================================

#[derive(Debug, Clone)]
pub struct KnnResult {
    pub indices: Vec<Vec<usize>>,
    pub dists_sq: Vec<Vec<f32>>,
}

fn pairwise_l2_sq_matrix(
    ctx: &ComputeContext,
    queries: &Tensor,
    points: &Tensor,
) -> TensorResult<Vec<f32>> {
    if let Some(backend) = SparseSpatialBackendRegistry::global().get(ctx.device_kind()) {
        if let Some(res) = backend.pairwise_l2_sq(ctx, queries, points)? {
            return Ok(res);
        }
    }
    let (q, d) = (queries.shape()[0], queries.shape()[1]);
    let n = points.shape()[0];
    let pv = points.to_f32_vec(ctx)?;
    let qv = queries.to_f32_vec(ctx)?;
    let mut dists = vec![0.0f32; q * n];
    for qi in 0..q {
        let q_row = &qv[qi * d..(qi + 1) * d];
        for pi in 0..n {
            let p_row = &pv[pi * d..(pi + 1) * d];
            dists[qi * n + pi] = q_row
                .iter()
                .zip(p_row.iter())
                .map(|(a, b)| {
                    let diff = a - b;
                    diff * diff
                })
                .sum();
        }
    }
    Ok(dists)
}

pub fn knn_search(
    ctx: &ComputeContext,
    points: &Tensor,
    queries: &Tensor,
    k: usize,
) -> TensorResult<KnnResult> {
    if !matches!(points.dtype(), ScalarDType::F32 | ScalarDType::F64)
        || !matches!(queries.dtype(), ScalarDType::F32 | ScalarDType::F64)
    {
        return Err(TensorError::InvalidArgument(
            "GATE-07: knn_search coordinates must be F32 or F64",
        ));
    }
    let sp = points.shape();
    let sq = queries.shape();
    if sp.len() != 2 || sq.len() != 2 || sp[1] != sq[1] || k == 0 || k > sp[0] {
        return Err(TensorError::ShapeMismatch("knn_search invalid shapes or k".into()));
    }
    let (n, q) = (sp[0], sq[0]);
    let dists = pairwise_l2_sq_matrix(ctx, queries, points)?;
    let mut indices = Vec::with_capacity(q);
    let mut dists_sq = Vec::with_capacity(q);
    for qi in 0..q {
        let mut pairs: Vec<(f32, usize)> = (0..n).map(|pi| (dists[qi * n + pi], pi)).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        indices.push(pairs[..k].iter().map(|&(_, idx)| idx).collect());
        dists_sq.push(pairs[..k].iter().map(|&(d2, _)| d2).collect());
    }
    Ok(KnnResult { indices, dists_sq })
}

pub fn radius_search(
    ctx: &ComputeContext,
    points: &Tensor,
    queries: &Tensor,
    radius: f32,
) -> TensorResult<Vec<(usize, usize, f32)>> {
    if !matches!(points.dtype(), ScalarDType::F32 | ScalarDType::F64)
        || !matches!(queries.dtype(), ScalarDType::F32 | ScalarDType::F64)
    {
        return Err(TensorError::InvalidArgument(
            "GATE-07: radius_search coordinates must be F32 or F64",
        ));
    }
    let sp = points.shape();
    let sq = queries.shape();
    if sp.len() != 2 || sq.len() != 2 || sp[1] != sq[1] || radius < 0.0 {
        return Err(TensorError::ShapeMismatch("radius_search invalid shapes or radius".into()));
    }
    let (n, q) = (sp[0], sq[0]);
    let r2 = radius * radius;
    let dists = pairwise_l2_sq_matrix(ctx, queries, points)?;
    let mut edges = Vec::new();
    for qi in 0..q {
        for pi in 0..n {
            let d2 = dists[qi * n + pi];
            if d2 <= r2 {
                edges.push((qi, pi, d2.sqrt()));
            }
        }
    }
    Ok(edges)
}

/// Reduction mode for segmented graph scatter aggregation (`scatter_reduce`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatterReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// Segmented scatter-reduce over edge/source rows `[E, D]` into `[num_dst, D]` by `dst_indices`.
pub fn scatter_reduce(
    ctx: &ComputeContext,
    src: &Tensor,
    dst_indices: &[usize],
    num_dst: usize,
    op: ScatterReduceOp,
) -> TensorResult<Tensor> {
    let ss = src.shape();
    if ss.len() != 2 || ss[0] != dst_indices.len() || num_dst == 0 {
        return Err(TensorError::ShapeMismatch(
            "scatter_reduce: expected src [E, D] matching dst_indices.len()".into(),
        ));
    }
    let (e_cnt, d) = (ss[0], ss[1]);
    if dst_indices.iter().any(|&dst| dst >= num_dst) {
        return Err(TensorError::InvalidArgument("scatter_reduce: dst index out of bounds"));
    }
    if ctx.device().handle().kind == DeviceKind::CUDA {
        let dst_i32: Vec<i32> = dst_indices.iter().map(|&v| v as i32).collect();
        let dst_t = DenseTensor::from_slice::<i32>(
            ctx,
            &[dst_i32.len().max(1) as i64],
            if dst_i32.is_empty() { &[0i32][..] } else { &dst_i32 },
        )?;
        let out_d = DenseTensor::allocate(ctx, &[num_dst as i64, d as i64], ScalarDType::F32)?;
        let kern = ctx.get_or_compile_source(
            "synop_l2_scatter_reduce_f32",
            "synop_l2_scatter_reduce_f32",
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            L2_SPARSE_GRAPH_CUDA_SRC.as_bytes(),
        )?;
        let op_tag: u64 = match op {
            ScatterReduceOp::Sum => 0,
            ScatterReduceOp::Mean => 1,
            ScatterReduceOp::Max => 2,
            ScatterReduceOp::Min => 3,
        };
        let total = num_dst * d;
        let bufs: [&dyn DeviceBuffer; 3] = [src.as_dense().buffer(), dst_t.buffer(), out_d.buffer()];
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(
                    LaunchGrid::new_1d(total.div_ceil(128) as u32, 128),
                    &bufs,
                    &[e_cnt as u64, num_dst as u64, d as u64, op_tag],
                ),
                &ctx.exec_ctx(),
            )
            .map_err(synop_compute::ComputeError::Hal)?;
        return Ok(Tensor::from_dense(out_d));
    }
    let sh = src.to_f32_vec(ctx)?;
    let init = match op {
        ScatterReduceOp::Sum | ScatterReduceOp::Mean => 0.0f32,
        ScatterReduceOp::Max => f32::NEG_INFINITY,
        ScatterReduceOp::Min => f32::INFINITY,
    };
    let mut out = vec![init; num_dst * d];
    let mut counts = vec![0usize; num_dst];

    for e in 0..e_cnt {
        let dst = dst_indices[e];
        if dst >= num_dst {
            return Err(TensorError::InvalidArgument("scatter_reduce: dst index out of bounds"));
        }
        counts[dst] += 1;
        let s_row = &sh[e * d..(e + 1) * d];
        let o_row = &mut out[dst * d..(dst + 1) * d];
        match op {
            ScatterReduceOp::Sum | ScatterReduceOp::Mean => {
                for j in 0..d {
                    o_row[j] += s_row[j];
                }
            }
            ScatterReduceOp::Max => {
                for j in 0..d {
                    if s_row[j] > o_row[j] {
                        o_row[j] = s_row[j];
                    }
                }
            }
            ScatterReduceOp::Min => {
                for j in 0..d {
                    if s_row[j] < o_row[j] {
                        o_row[j] = s_row[j];
                    }
                }
            }
        }
    }

    for dst in 0..num_dst {
        let o_row = &mut out[dst * d..(dst + 1) * d];
        if counts[dst] == 0 {
            if matches!(op, ScatterReduceOp::Max | ScatterReduceOp::Min) {
                o_row.fill(0.0);
            }
        } else if op == ScatterReduceOp::Mean {
            let inv = 1.0 / (counts[dst] as f32);
            for v in o_row.iter_mut() {
                *v *= inv;
            }
        }
    }

    Tensor::from_f32(ctx, &[num_dst as i64, d as i64], &out)
}

/// Numerically stable per-destination-node edge softmax (`[E, H]` -> `[E, H]`),
/// the core normalization primitive for GAT / GATv2 / GraphTransformer attention.
pub fn scatter_softmax(
    edge_logits: &[f32],
    dst_indices: &[usize],
    num_dst: usize,
    num_heads: usize,
) -> TensorResult<Vec<f32>> {
    let e_cnt = dst_indices.len();
    if edge_logits.len() != e_cnt * num_heads || num_dst == 0 || num_heads == 0 {
        return Err(TensorError::ShapeMismatch(
            "scatter_softmax: logits length mismatch".into(),
        ));
    }
    let mut max_per_dst = vec![f64::NEG_INFINITY; num_dst * num_heads];
    for e in 0..e_cnt {
        let dst = dst_indices[e];
        if dst >= num_dst {
            return Err(TensorError::InvalidArgument("scatter_softmax: dst index out of bounds"));
        }
        for h in 0..num_heads {
            let v = edge_logits[e * num_heads + h] as f64;
            let slot = &mut max_per_dst[dst * num_heads + h];
            if v > *slot {
                *slot = v;
            }
        }
    }
    let mut exp_vals = vec![0.0f64; e_cnt * num_heads];
    let mut sum_per_dst = vec![0.0f64; num_dst * num_heads];
    for e in 0..e_cnt {
        let dst = dst_indices[e];
        for h in 0..num_heads {
            let ex = (edge_logits[e * num_heads + h] as f64 - max_per_dst[dst * num_heads + h]).exp();
            exp_vals[e * num_heads + h] = ex;
            sum_per_dst[dst * num_heads + h] += ex;
        }
    }
    let mut out = vec![0.0f32; e_cnt * num_heads];
    let fill_edge = |e: usize, out_row: &mut [f32]| {
        let dst = dst_indices[e];
        for h in 0..num_heads {
            let denom = sum_per_dst[dst * num_heads + h].max(1e-30);
            out_row[h] = (exp_vals[e * num_heads + h] / denom) as f32;
        }
    };
    if e_cnt <= 256 {
        for (e, row) in out.chunks_exact_mut(num_heads).enumerate() {
            fill_edge(e, row);
        }
    } else {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(e_cnt.div_ceil(256));
        if threads <= 1 {
            for (e, row) in out.chunks_exact_mut(num_heads).enumerate() {
                fill_edge(e, row);
            }
        } else {
            let edges_per_thread = e_cnt.div_ceil(threads);
            let elems_per_thread = edges_per_thread * num_heads;
            let fill_ref = &fill_edge;
            std::thread::scope(|s| {
                for (t_idx, band) in out.chunks_mut(elems_per_thread).enumerate() {
                    let base_e = t_idx * edges_per_thread;
                    s.spawn(move || {
                        for (rel, row) in band.chunks_exact_mut(num_heads).enumerate() {
                            fill_ref(base_e + rel, row);
                        }
                    });
                }
            });
        }
    }
    Ok(out)
}

/// PointNet++ capped-K ball query: for each query point, returns up to `max_samples` point
/// indices within Euclidean `radius`, sorted by distance (pads remaining slots with the first
/// matched neighbor or `usize::MAX` if no points fall in the ball).
pub fn ball_query(
    ctx: &ComputeContext,
    points: &Tensor,
    queries: &Tensor,
    radius: f32,
    max_samples: usize,
) -> TensorResult<Vec<Vec<usize>>> {
    if max_samples == 0 || radius < 0.0 {
        return Err(TensorError::InvalidArgument("ball_query: invalid radius or max_samples"));
    }
    let sp = points.shape();
    let sq = queries.shape();
    if sp.len() != 2 || sq.len() != 2 || sp[1] != sq[1] {
        return Err(TensorError::ShapeMismatch("ball_query: expected 2D [N,D] and [Q,D]".into()));
    }
    let (n, q) = (sp[0], sq[0]);
    let r2 = radius * radius;
    let dists = pairwise_l2_sq_matrix(ctx, queries, points)?;
    let mut out: Vec<Vec<usize>> = (0..q).map(|_| Vec::new()).collect();
    let compute_queries = |q0: usize, sub: &mut [Vec<usize>]| {
        for (rel, slot) in sub.iter_mut().enumerate() {
            let qi = q0 + rel;
            let mut hits: Vec<(f32, usize)> = (0..n)
                .filter_map(|pi| {
                    let d2 = dists[qi * n + pi];
                    if d2 <= r2 { Some((d2, pi)) } else { None }
                })
                .collect();
            hits.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut row = Vec::with_capacity(max_samples);
            if hits.is_empty() {
                row.resize(max_samples, usize::MAX);
            } else {
                let first = hits[0].1;
                for &(_, pi) in hits.iter().take(max_samples) {
                    row.push(pi);
                }
                while row.len() < max_samples {
                    row.push(first);
                }
            }
            *slot = row;
        }
    };
    if let Some(cpu) = ctx.cpu_device() {
        cpu.pool().parallel_for_slice_mut(&mut out, 16, compute_queries);
    } else if out.len() <= 16 {
        compute_queries(0, &mut out);
    } else {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(out.len().div_ceil(16));
        if threads <= 1 {
            compute_queries(0, &mut out);
        } else {
            let stride = out.len().div_ceil(threads);
            let compute_ref = &compute_queries;
            std::thread::scope(|s| {
                for (t_idx, band) in out.chunks_mut(stride).enumerate() {
                    let start = t_idx * stride;
                    s.spawn(move || compute_ref(start, band));
                }
            });
        }
    }
    Ok(out)
}

/// Deterministic Farthest Point Sampling (FPS) over `[N, D]` coordinates, selecting `num_samples`
/// maximally spread centroids starting from `start_idx`.
pub fn farthest_point_sampling(
    ctx: &ComputeContext,
    points: &Tensor,
    num_samples: usize,
    start_idx: usize,
) -> TensorResult<Vec<usize>> {
    let sp = points.shape();
    if sp.len() != 2 || num_samples == 0 || num_samples > sp[0] || start_idx >= sp[0] {
        return Err(TensorError::InvalidArgument(
            "farthest_point_sampling: invalid points shape, num_samples, or start_idx",
        ));
    }
    let (n, d) = (sp[0], sp[1]);
    let pv = points.to_f32_vec(ctx)?;
    let mut selected = Vec::with_capacity(num_samples);
    let mut min_dist = vec![f32::INFINITY; n];
    let mut cur = start_idx;
    for _ in 0..num_samples {
        selected.push(cur);
        let c_row = &pv[cur * d..(cur + 1) * d];
        let mut best_next = cur;
        let mut best_d2 = -1.0f32;
        for i in 0..n {
            let p_row = &pv[i * d..(i + 1) * d];
            let mut d2 = 0.0f32;
            for j in 0..d {
                let diff = p_row[j] - c_row[j];
                d2 += diff * diff;
            }
            if d2 < min_dist[i] {
                min_dist[i] = d2;
            }
            if min_dist[i] > best_d2 {
                best_d2 = min_dist[i];
                best_next = i;
            }
        }
        cur = best_next;
    }
    Ok(selected)
}

/// GPU-accelerated segmented edge softmax (`[E, H]` -> `[E, H]`) for GAT/GATv2/GraphTransformer.
pub fn scatter_softmax_gpu(
    ctx: &ComputeContext,
    edge_logits: &Tensor,
    dst_indices: &[usize],
    num_dst: usize,
) -> TensorResult<Tensor> {
    let sh = edge_logits.shape();
    if sh.len() != 2 || sh[0] != dst_indices.len() || num_dst == 0 {
        return Err(TensorError::ShapeMismatch(
            "scatter_softmax_gpu: expected edge_logits [E, H] matching dst_indices".into(),
        ));
    }
    let (e_cnt, h) = (sh[0], sh[1]);
    if ctx.device().handle().kind != DeviceKind::CUDA {
        let host = edge_logits.to_f32_vec(ctx)?;
        let out = scatter_softmax(&host, dst_indices, num_dst, h)?;
        return Tensor::from_f32(ctx, &[e_cnt as i64, h as i64], &out);
    }
    let dst_i32: Vec<i32> = dst_indices.iter().map(|&v| v as i32).collect();
    let dst_t = DenseTensor::from_slice::<i32>(
        ctx,
        &[dst_i32.len().max(1) as i64],
        if dst_i32.is_empty() { &[0i32][..] } else { &dst_i32 },
    )?;
    let out_d = DenseTensor::allocate(ctx, &[e_cnt as i64, h as i64], ScalarDType::F32)?;
    let kern = ctx.get_or_compile_source(
        "synop_l2_scatter_softmax_f32",
        "synop_l2_scatter_softmax_f32",
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        L2_SPARSE_GRAPH_CUDA_SRC.as_bytes(),
    )?;
    let total = e_cnt * h;
    let bufs: [&dyn DeviceBuffer; 3] = [edge_logits.as_dense().buffer(), dst_t.buffer(), out_d.buffer()];
    ctx.device()
        .launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(128) as u32, 128),
                &bufs,
                &[e_cnt as u64, num_dst as u64, h as u64],
            ),
            &ctx.exec_ctx(),
        )
        .map_err(synop_compute::ComputeError::Hal)?;
    Ok(Tensor::from_dense(out_d))
}
