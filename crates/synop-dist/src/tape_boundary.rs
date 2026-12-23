//! Distributed Autograd Tape Boundaries (`synop-dist` ↔ `synop-autograd::Tape::register_boundary`).
//!
//! Bridges `CollectiveBackend` (`NcclCollectiveBackend` / `InProcessCollectiveBackend`) and
//! `AnalysisEngine` / `Tape` using the universal `OpRecord::CustomVjp` boundary node:
//! - [`all_reduce_on_tapes`]: Multi-rank differentiable `AllReduce` (`Sum` / `Avg`) whose backward
//!   synchronizes per-rank `Tape::into_backward*` threads via a barrier and executes a single
//!   collective `AllReduce` across all ranks.
//! - [`connect_pipeline_stage`]: Links an upstream stage's local `Tape` (`GPU k`) into the
//!   downstream stage's local `Tape` (`GPU k+1`) via a single consuming `CustomVjp` boundary node,
//!   chaining arbitrarily deep `GPU 0 -> 1 -> ... -> N-1` pipelines with mid-sweep memory release.
//! - [`sync_grad_maps_all_reduce`]: Synchronizes per-rank [`GradMap`]s produced by
//!   [`synop_autograd::AnalysisEngine`] across all ranks via `CollectiveBackend::all_reduce`.

use std::sync::{Arc, Barrier, Mutex};

use synop_autograd::{GradMap, GradStore, ParamId, Tape, TrackedTensor};
use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use crate::backend::{CollectiveBackend, ReduceOp};

struct SharedAllReduceSlot {
    barrier: Barrier,
    backend: Arc<dyn CollectiveBackend>,
    ctxs: Vec<Arc<ComputeContext>>,
    op: ReduceOp,
    grads: Mutex<Vec<Option<DenseTensor>>>,
    error: Mutex<Option<&'static str>>,
}

/// Registers a differentiable multi-rank `AllReduce` (`Sum` or `Avg`) across `world_size` local
/// `Tape`s using `Tape::register_boundary` (`OpRecord::CustomVjp`).
///
/// - **Forward**: clones each rank's input tensor and runs `backend.all_reduce(ctxs, &mut outs, op)`.
/// - **Backward**: when each rank runs `Tape::into_backward*` concurrently (e.g. inside
///   `std::thread::scope`), every rank deposits its upstream `grad_out` into a barrier-synchronized
///   slot, rank 0 executes `backend.all_reduce` with the same `ReduceOp`, and every rank receives
///   its exact reduced input gradient.
pub fn all_reduce_on_tapes(
    ctxs: &[Arc<ComputeContext>],
    backend: &Arc<dyn CollectiveBackend>,
    tapes: &mut [Tape],
    inputs: &[TrackedTensor],
    op: ReduceOp,
) -> ComputeResult<Vec<TrackedTensor>> {
    let world = ctxs.len();
    if world == 0 || tapes.len() != world || inputs.len() != world {
        return Err(ComputeError::InvalidArgument(
            "all_reduce_on_tapes: ctxs, tapes, and inputs must have identical non-zero length",
        ));
    }
    if !matches!(op, ReduceOp::Sum | ReduceOp::Avg) {
        return Err(ComputeError::InvalidArgument(
            "all_reduce_on_tapes: differentiable AllReduce supports ReduceOp::Sum or ReduceOp::Avg",
        ));
    }

    // Forward collective across all ranks.
    let mut outs: Vec<DenseTensor> = inputs.iter().map(|t| t.data().clone()).collect();
    backend.all_reduce(ctxs, &mut outs, op)?;

    let slot = Arc::new(SharedAllReduceSlot {
        barrier: Barrier::new(world),
        backend: Arc::clone(backend),
        ctxs: ctxs.to_vec(),
        op,
        grads: Mutex::new(vec![None; world]),
        error: Mutex::new(None),
    });

    let mut tracked_outs = Vec::with_capacity(world);
    for rank in 0..world {
        let slot_bwd = Arc::clone(&slot);
        let y = tapes[rank].register_boundary(
            &[&inputs[rank]],
            outs[rank].clone(),
            "dist_all_reduce",
            Box::new(move |_bctx, grad_out| {
                {
                    let mut guard = slot_bwd.grads.lock().map_err(|_| {
                        ComputeError::InvalidArgument("all_reduce_on_tapes: poisoned grad slot")
                    })?;
                    guard[rank] = Some(grad_out.clone());
                }
                // Phase 1: wait until every rank has deposited its upstream grad_out.
                slot_bwd.barrier.wait();

                if rank == 0 {
                    let mut guard = slot_bwd.grads.lock().map_err(|_| {
                        ComputeError::InvalidArgument("all_reduce_on_tapes: poisoned grad slot")
                    })?;
                    let mut buf: Vec<DenseTensor> = Vec::with_capacity(slot_bwd.ctxs.len());
                    for g in guard.iter_mut() {
                        buf.push(g.take().ok_or(ComputeError::InvalidArgument(
                            "all_reduce_on_tapes: missing rank grad_out",
                        ))?);
                    }
                    if let Err(_e) = slot_bwd.backend.all_reduce(&slot_bwd.ctxs, &mut buf, slot_bwd.op)
                    {
                        if let Ok(mut err_g) = slot_bwd.error.lock() {
                            *err_g = Some("all_reduce_on_tapes: backward collective failed");
                        }
                    } else {
                        for (dst, reduced) in guard.iter_mut().zip(buf.into_iter()) {
                            *dst = Some(reduced);
                        }
                    }
                }

                // Phase 2: wait until rank 0 finishes collective reduction.
                slot_bwd.barrier.wait();

                if let Ok(err_g) = slot_bwd.error.lock() {
                    if let Some(msg) = *err_g {
                        return Err(ComputeError::InvalidArgument(msg));
                    }
                }
                let mut guard = slot_bwd.grads.lock().map_err(|_| {
                    ComputeError::InvalidArgument("all_reduce_on_tapes: poisoned grad slot")
                })?;
                let reduced = guard[rank].take().ok_or(ComputeError::InvalidArgument(
                    "all_reduce_on_tapes: missing reduced grad",
                ))?;
                Ok(vec![reduced])
            }),
        )?;
        tracked_outs.push(y);
    }

    Ok(tracked_outs)
}

/// Connects an upstream pipeline stage's local `Tape` (`stage_k`, e.g. GPU `k`) to a downstream
/// stage's local `Tape` (`stage_next`, e.g. GPU `k+1`) through a single `CustomVjp` boundary node.
///
/// When `stage_next` runs `into_backward*`, the boundary callback receives `grad_activation` from
/// stage `k+1`, rewinds `stage_k` with consuming `into_backward` (immediately releasing stage `k`'s
/// intermediates mid-sweep), stores stage `k`'s [`GradStore`] into `stage_k_grad_sink`, and
/// returns the activation gradient for any upstream proxy leaves on `stage_next`.
pub fn connect_pipeline_stage(
    upstream_tape: Tape,
    upstream_output: TrackedTensor,
    downstream_tape: &mut Tape,
    upstream_ctx: Arc<ComputeContext>,
    downstream_ctx: Arc<ComputeContext>,
    stage_grad_sink: Arc<Mutex<Option<GradStore>>>,
) -> ComputeResult<TrackedTensor> {
    // Transfer activation across device contexts (zero-copy clone on same device, host-mediated copy across devices).
    let transferred = transfer_tensor(upstream_output.data(), &upstream_ctx, &downstream_ctx)?;
    let anchor = downstream_tape.leaf(transferred.clone(), upstream_output.requires_grad());

    let up_slot = Arc::new(Mutex::new(Some((upstream_tape, upstream_output))));
    let up_ctx = Arc::clone(&upstream_ctx);
    let down_ctx = Arc::clone(&downstream_ctx);

    downstream_tape.register_boundary(
        &[&anchor],
        transferred,
        "dist_pipeline_stage",
        Box::new(move |_bctx, grad_from_downstream| {
            let grad_for_upstream =
                transfer_tensor(grad_from_downstream, &down_ctx, &up_ctx)?;
            let mut slot = up_slot.lock().map_err(|_| {
                ComputeError::InvalidArgument("connect_pipeline_stage: poisoned upstream tape slot")
            })?;
            let (tape_k, out_k) = slot.take().ok_or(ComputeError::InvalidArgument(
                "connect_pipeline_stage: upstream stage tape already consumed",
            ))?;
            // Consuming backward releases upstream stage intermediates immediately mid-sweep.
            let gstore = tape_k.into_backward(&out_k, grad_for_upstream)?;
            if let Ok(mut sink) = stage_grad_sink.lock() {
                *sink = Some(gstore);
            }
            Ok(vec![grad_from_downstream.clone()])
        }),
    )
}

/// Device-direct P2P pipeline stage boundary backed by [`CollectiveBackend::send_recv_ring`]
/// (`ncclSend`/`ncclRecv` on multi-GPU VRAM with zero host roundtrip).
///
/// Transfers `upstream_output` from `pair_ctxs[0]` (upstream GPU) directly to `pair_ctxs[1]`
/// (downstream GPU) during forward, and transfers `grad_from_downstream` back from `pair_ctxs[1]`
/// to `pair_ctxs[0]` during backward before rewinding `upstream_tape` via consuming `into_backward`.
pub fn connect_pipeline_stage_p2p(
    upstream_tape: Tape,
    upstream_output: TrackedTensor,
    downstream_tape: &mut Tape,
    pair_ctxs: [Arc<ComputeContext>; 2],
    pair_backend: Arc<dyn CollectiveBackend>,
    stage_grad_sink: Arc<Mutex<Option<GradStore>>>,
) -> ComputeResult<TrackedTensor> {
    let dims: Vec<i64> = (0..upstream_output.data().rank())
        .map(|i| upstream_output.data().dims()[i] as i64)
        .collect();
    let dtype = upstream_output.data().dtype();

    // Forward P2P transfer (rank 0 -> rank 1 via 2-rank send_recv_ring with shift = 1).
    let dummy_send_down = DenseTensor::allocate(&pair_ctxs[1], &dims, dtype)?;
    let mut recv_fwd = vec![
        DenseTensor::allocate(&pair_ctxs[0], &dims, dtype)?,
        DenseTensor::allocate(&pair_ctxs[1], &dims, dtype)?,
    ];
    pair_backend.send_recv_ring(
        &pair_ctxs,
        &[upstream_output.data().clone(), dummy_send_down],
        &mut recv_fwd,
        1,
    )?;
    let transferred = recv_fwd.swap_remove(1);
    let anchor = downstream_tape.leaf(transferred.clone(), upstream_output.requires_grad());

    let up_slot = Arc::new(Mutex::new(Some((upstream_tape, upstream_output))));
    downstream_tape.register_boundary(
        &[&anchor],
        transferred,
        "dist_pipeline_stage_p2p",
        Box::new(move |_bctx, grad_from_downstream| {
            // Backward P2P transfer (rank 1 -> rank 0 via 2-rank send_recv_ring with shift = 1).
            let dummy_send_up = DenseTensor::allocate(&pair_ctxs[0], &dims, dtype)?;
            let mut recv_bwd = vec![
                DenseTensor::allocate(&pair_ctxs[0], &dims, dtype)?,
                DenseTensor::allocate(&pair_ctxs[1], &dims, dtype)?,
            ];
            pair_backend.send_recv_ring(
                &pair_ctxs,
                &[dummy_send_up, grad_from_downstream.clone()],
                &mut recv_bwd,
                1,
            )?;
            let grad_for_upstream = recv_bwd.swap_remove(0);

            let mut slot = up_slot.lock().map_err(|_| {
                ComputeError::InvalidArgument(
                    "connect_pipeline_stage_p2p: poisoned upstream tape slot",
                )
            })?;
            let (tape_k, out_k) = slot.take().ok_or(ComputeError::InvalidArgument(
                "connect_pipeline_stage_p2p: upstream stage tape already consumed",
            ))?;
            let gstore = tape_k.into_backward(&out_k, grad_for_upstream)?;
            if let Ok(mut sink) = stage_grad_sink.lock() {
                *sink = Some(gstore);
            }
            Ok(vec![grad_from_downstream.clone()])
        }),
    )
}

/// Synchronizes per-rank [`GradMap`]s produced by [`synop_autograd::AnalysisEngine`] across all
/// ranks via `CollectiveBackend::all_reduce` (e.g. `ReduceOp::Avg` for DDP).
///
/// Enforces identical `ParamId` sets across all ranks before issuing the collective.
pub fn sync_grad_maps_all_reduce(
    ctxs: &[Arc<ComputeContext>],
    backend: &Arc<dyn CollectiveBackend>,
    grad_maps: &mut [GradMap],
    op: ReduceOp,
) -> ComputeResult<()> {
    let world = ctxs.len();
    if world == 0 || grad_maps.len() != world {
        return Err(ComputeError::InvalidArgument(
            "sync_grad_maps_all_reduce: ctxs and grad_maps length mismatch",
        ));
    }
    if world == 1 {
        return Ok(());
    }

    let mut param_ids: Vec<ParamId> = grad_maps[0].iter().map(|(pid, _)| pid).collect();
    param_ids.sort_unstable();

    for pid in param_ids {
        let mut per_rank: Vec<DenseTensor> = Vec::with_capacity(world);
        for gm in grad_maps.iter() {
            let g = gm.get(pid).ok_or(ComputeError::InvalidArgument(
                "sync_grad_maps_all_reduce: ParamId missing on one or more ranks",
            ))?;
            per_rank.push(g.clone());
        }
        backend.all_reduce(ctxs, &mut per_rank, op)?;
        for (gm, reduced) in grad_maps.iter_mut().zip(per_rank.into_iter()) {
            gm.insert(pid, reduced);
        }
    }
    Ok(())
}

fn transfer_tensor(
    src: &DenseTensor,
    src_ctx: &ComputeContext,
    dst_ctx: &ComputeContext,
) -> ComputeResult<DenseTensor> {
    if Arc::ptr_eq(src_ctx.device(), dst_ctx.device()) {
        return Ok(src.clone());
    }
    let dims: Vec<i64> = (0..src.rank()).map(|i| src.dims()[i] as i64).collect();
    let host = src.to_f32_vec(src_ctx)?;
    DenseTensor::from_f32_slice(dst_ctx, &dims, &host)
}
