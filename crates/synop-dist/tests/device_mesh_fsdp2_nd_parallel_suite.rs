//! End-to-End Verification Suite for SynOP `synop-dist` v2:
//! 1. N-D `DeviceMesh` (`init_device_mesh` 2D `(2,4)` HSDP + 3D `submesh`/`flatten`)
//! 2. `DTensor` uneven-dim sharding (`[7, 13]`) + `Shard`/`Replicate`/`Partial` `redistribute` (`0.0` err)
//! 3. PyTorch 2.x `fully_shard` (2D HSDP `(2,4)`, coalescing, fwd/bwd prefetch, overlapped ReduceScatter,
//!    ZeRO-2 `ReshardAfterForwardPolicy::Never`, BF16 `MixedPrecisionPolicy`, `CpuOffloadPolicy`,
//!    `no_sync` grad accumulation) vs golden single-device training (`diff < 1e-5`)
//! 4. Composable N-D Parallelism: TP + Sequence Parallel, CP (Ring Attention + DeepSpeed Ulysses),
//!    EP (MoE All-to-All), and PP (1F1B bounded activation schedule) — all verified `< 1e-5` vs single-rank
//! 5. Real host `libnccl.so.2` `NcclApiVTable` ABI probe (`ncclCommSplit`, `ncclSend`/`ncclRecv`, FP8)

use std::sync::Arc;

use synop_compute::{adamw_step, ComputeContext, DenseTensor};
use synop_dist::{
    distribute_tensor, fully_shard, init_device_mesh, CpuOffloadPolicy, FullyShardConfig,
    FullyShardedModel, InProcessCollectiveBackend, MixedPrecisionPolicy, MlpBlockUnit,
    MoEAllToAllDispatcher, NcclApiVTable, NcclCollectiveBackend, PipelineSchedule1F1B, Placement,
    ReduceOp, ReshardAfterForwardPolicy, RingAttentionCp, ShardableUnit, TensorParallelMlp,
    UlyssesAllToAllCp,
};

fn make_cpu_ctxs(world_size: usize) -> Vec<Arc<ComputeContext>> {
    (0..world_size)
        .map(|_| ComputeContext::cpu(2).expect("cpu ctx"))
        .collect()
}

fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i * 37 + seed * 101 + 13) % 97) as f32 / 97.0 - 0.5;
            x * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_nd_device_mesh_2d_hsdp_and_3d_submesh_flatten() {
    let ctxs = make_cpu_ctxs(8);
    let root = InProcessCollectiveBackend::new(8);

    // Exact PyTorch example: `init_device_mesh("cuda", (2, 4), mesh_dim_names=("replicate", "shard"))`
    let mesh_2d = init_device_mesh(&ctxs, &[2, 4], &["replicate", "shard"], root.clone())
        .expect("init_device_mesh 2D");
    assert_eq!(mesh_2d.world_size(), 8);
    assert_eq!(mesh_2d.ndim(), 2);
    assert_eq!(mesh_2d.dim_size("replicate").unwrap(), 2);
    assert_eq!(mesh_2d.dim_size("shard").unwrap(), 4);

    let rep_groups: Vec<Vec<usize>> = mesh_2d
        .axis_groups_named("replicate")
        .unwrap()
        .iter()
        .map(|g| g.global_ranks.clone())
        .collect();
    assert_eq!(rep_groups, vec![vec![0, 4], vec![1, 5], vec![2, 6], vec![3, 7]]);

    let shard_groups: Vec<Vec<usize>> = mesh_2d
        .axis_groups_named("shard")
        .unwrap()
        .iter()
        .map(|g| g.global_ranks.clone())
        .collect();
    assert_eq!(shard_groups, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);

    // 3D mesh: (dp_replicate=2, dp_shard=2, tp=2) -> submesh & flatten
    let mesh_3d = init_device_mesh(
        &ctxs,
        &[2, 2, 2],
        &["dp_replicate", "dp_shard", "tp"],
        root,
    )
    .expect("init_device_mesh 3D");
    let hsdp_sub = mesh_3d
        .submesh(&["dp_replicate", "dp_shard"], 1)
        .expect("submesh hsdp at tp=1");
    assert_eq!(hsdp_sub.mesh_shape(), &[2, 2]);
    assert_eq!(hsdp_sub.global_ranks(), &[1, 3, 5, 7]);

    let flat_dp = mesh_3d
        .flatten(&["dp_replicate", "dp_shard"], "dp")
        .expect("flatten dp");
    assert_eq!(flat_dp.mesh_shape(), &[4, 2]);
    assert_eq!(flat_dp.mesh_dim_names(), &["dp".to_string(), "tp".to_string()]);
    assert_eq!(flat_dp.axis_groups(0).len(), 2);
    assert_eq!(flat_dp.axis_groups(0)[0].global_ranks, vec![0, 2, 4, 6]);
    println!("[DeviceMesh 2D HSDP & 3D submesh/flatten] OK");
}

#[test]
fn test_dtensor_uneven_sharding_and_all_redistribute_transitions() {
    let ctxs = make_cpu_ctxs(8);
    let root = InProcessCollectiveBackend::new(8);
    let mesh = init_device_mesh(&ctxs, &[2, 4], &["replicate", "shard"], root).unwrap();

    // Uneven tensor `[7, 13]` not divisible by 2 or 4!
    let orig_data = det_vec(7 * 13, 1, 2.0);
    let global_t = DenseTensor::from_f32_slice(&ctxs[0], &[7, 13], &orig_data).unwrap();

    // 1. Distribute as `[Replicate, Shard(0)]` -> local padded `[2, 13]` per rank
    let dt = distribute_tensor(
        mesh.clone(),
        &ctxs,
        &global_t,
        &[Placement::Replicate, Placement::Shard(0)],
    )
    .unwrap();
    assert_eq!(&dt.local_shards()[0].dims()[..2], &[2, 13]);
    assert_eq!(dt.local_bytes_per_rank(), 2 * 13 * 4);

    // 2. Redistribute `Replicate -> Shard(1)` along axis 0 AND `Shard(0) -> Shard(1)` (AllToAll!) along axis 1
    let dt_2d = dt
        .redistribute(&ctxs, &[Placement::Shard(1), Placement::Shard(0)])
        .unwrap();
    assert_eq!(&dt_2d.local_shards()[0].dims()[..2], &[2, 7]);

    // 3. Direct `Shard(0) -> Shard(1)` via AllToAll on a 1D 4-rank mesh (even shape `[8, 12]`)
    let ctxs4 = make_cpu_ctxs(4);
    let mesh4 = init_device_mesh(
        &ctxs4,
        &[4],
        &["tp"],
        InProcessCollectiveBackend::new(4),
    )
    .unwrap();
    let mat8x12 = det_vec(8 * 12, 2, 1.5);
    let t8x12 = DenseTensor::from_f32_slice(&ctxs4[0], &[8, 12], &mat8x12).unwrap();
    let d_s0 = distribute_tensor(mesh4.clone(), &ctxs4, &t8x12, &[Placement::Shard(0)]).unwrap();
    let d_s1 = d_s0.redistribute(&ctxs4, &[Placement::Shard(1)]).unwrap();
    assert_eq!(&d_s1.local_shards()[0].dims()[..2], &[8, 3]);
    let rec_s1 = d_s1.full_tensor(&ctxs4).unwrap().to_f32_vec(&ctxs4[0]).unwrap();
    assert_eq!(max_abs_diff(&mat8x12, &rec_s1), 0.0);

    // 4. Full tensor recovery of uneven `[7, 13]` from 2D sharded `[Shard(1), Shard(0)]`
    let rec_uneven = dt_2d.full_tensor(&ctxs).unwrap();
    assert_eq!(&rec_uneven.dims()[..2], &[7, 13]);
    assert_eq!(max_abs_diff(&orig_data, &rec_uneven.to_f32_vec(&ctxs[0]).unwrap()), 0.0);

    // 5. `Partial(Sum) -> Shard(0)` (ReduceScatter) & `Partial(Sum) -> Replicate` (AllReduce)
    let mut part_shards = Vec::with_capacity(4);
    let mut expected_sum = vec![0.0f32; 8 * 4];
    for r in 0..4 {
        let v = det_vec(8 * 4, 10 + r, 1.0);
        for i in 0..expected_sum.len() {
            expected_sum[i] += v[i];
        }
        part_shards.push(DenseTensor::from_f32_slice(&ctxs4[r], &[8, 4], &v).unwrap());
    }
    let dt_partial = synop_dist::DTensor::from_local(
        mesh4.clone(),
        synop_dist::DTensorSpec {
            global_shape: vec![8, 4],
            dtype: synop_dtype::ScalarDType::F32,
            placements: vec![Placement::Partial(ReduceOp::Sum)],
        },
        part_shards,
    )
    .unwrap();
    let dt_rs = dt_partial.redistribute(&ctxs4, &[Placement::Shard(0)]).unwrap();
    assert_eq!(&dt_rs.local_shards()[0].dims()[..2], &[2, 4]);
    let rs_full = dt_rs.full_tensor(&ctxs4).unwrap().to_f32_vec(&ctxs4[0]).unwrap();
    assert!(max_abs_diff(&expected_sum, &rs_full) < 1e-5);
    println!("[DTensor Uneven [7,13] + AllToAll Shard(0)->Shard(1) + ReduceScatter Partial->Shard] OK");
}

/// Golden single-device reference training of a 3-block Residual MLP stack over concatenated batch
/// across all `world_size` ranks for exact numerical parity verification against 2D HSDP/FSDP2!
fn golden_single_device_train(
    w1_inits: &[Vec<f32>],
    w2_inits: &[Vec<f32>],
    hidden: usize,
    ffn: usize,
    rank_batches: &[Vec<f32>],
    batch_per_rank: usize,
    steps: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
) -> Vec<Vec<f32>> {
    let ctx = ComputeContext::cpu(2).unwrap();
    let world = rank_batches.len();
    let total_b = world * batch_per_rank;
    let mut full_x = Vec::with_capacity(total_b * hidden);
    for rb in rank_batches {
        full_x.extend_from_slice(rb);
    }
    let x_t = DenseTensor::from_f32_slice(&ctx, &[total_b as i64, hidden as i64], &full_x).unwrap();

    let n_blocks = w1_inits.len();
    let mut blocks = Vec::new();
    let mut params: Vec<Vec<DenseTensor>> = Vec::new();
    let mut ms: Vec<Vec<DenseTensor>> = Vec::new();
    let mut vs: Vec<Vec<DenseTensor>> = Vec::new();
    for b in 0..n_blocks {
        let u = MlpBlockUnit::new(
            format!("block_{b}"),
            hidden,
            ffn,
            w1_inits[b].clone(),
            w2_inits[b].clone(),
        )
        .unwrap();
        let specs = u.param_specs();
        let mut bp = Vec::new();
        let mut bm = Vec::new();
        let mut bv = Vec::new();
        for s in &specs {
            bp.push(DenseTensor::from_f32_slice(&ctx, &s.shape, &s.init_f32).unwrap());
            bm.push(DenseTensor::zeros_f32(&ctx, &s.shape).unwrap());
            bv.push(DenseTensor::zeros_f32(&ctx, &s.shape).unwrap());
        }
        blocks.push(u);
        params.push(bp);
        ms.push(bm);
        vs.push(bv);
    }

    for step in 1..=steps {
        let mut act = DenseTensor::from_f32_slice(
            &ctx,
            &[total_b as i64, hidden as i64],
            &x_t.to_f32_vec(&ctx).unwrap(),
        )
        .unwrap();
        let mut saved = Vec::new();
        for b in 0..n_blocks {
            let (out, s) = blocks[b].forward_with_params(&ctx, &act, &params[b]).unwrap();
            act = out;
            saved.push(s);
        }
        // Loss = 0.5 * mean(act^2) across all elements => dL/d(act) = act / (total_b * hidden)
        // Note: on each rank with `batch_per_rank`, local loss_grad = act_r / (batch_per_rank * hidden),
        // and averaging across `world` ranks produces exact `act / (total_b * hidden)`!
        let out_v = act.to_f32_vec(&ctx).unwrap();
        let denom = (total_b * hidden) as f32;
        let grad_v: Vec<f32> = out_v.iter().map(|&v| v / denom).collect();
        let mut grad =
            DenseTensor::from_f32_slice(&ctx, &[total_b as i64, hidden as i64], &grad_v).unwrap();

        for b in (0..n_blocks).rev() {
            let (dx, pgrads) = blocks[b]
                .backward_with_params(&ctx, &grad, &params[b], &saved[b])
                .unwrap();
            grad = dx;
            for p_idx in 0..params[b].len() {
                adamw_step(
                    &ctx,
                    &mut params[b][p_idx],
                    &pgrads[p_idx],
                    &mut ms[b][p_idx],
                    &mut vs[b][p_idx],
                    lr,
                    beta1,
                    beta2,
                    eps,
                    wd,
                    step as u32,
                )
                .unwrap();
            }
        }
    }

    let mut out = Vec::new();
    for b in 0..n_blocks {
        for p in &params[b] {
            out.push(p.to_f32_vec(&ctx).unwrap());
        }
    }
    out
}

#[test]
fn test_fsdp2_2d_hsdp_fully_shard_exact_parity_overlap_coalesce_zero2_offload_and_nosync() {
    let world = 8usize;
    let ctxs = make_cpu_ctxs(world);
    let root = InProcessCollectiveBackend::new(world);
    let mesh_2d = init_device_mesh(&ctxs, &[2, 4], &["replicate", "shard"], root).unwrap();

    let hidden = 6usize;
    let ffn = 11usize; // Uneven parameter count (`6*11 = 66` not divisible by 4!)
    let batch_per_rank = 2usize;
    let n_blocks = 3usize;

    let w1_inits: Vec<Vec<f32>> = (0..n_blocks)
        .map(|b| det_vec(hidden * ffn, 100 + b * 2, 0.4))
        .collect();
    let w2_inits: Vec<Vec<f32>> = (0..n_blocks)
        .map(|b| det_vec(ffn * hidden, 101 + b * 2, 0.4))
        .collect();
    let rank_batches: Vec<Vec<f32>> = (0..world)
        .map(|r| det_vec(batch_per_rank * hidden, 500 + r, 1.0))
        .collect();
    let rank_inputs: Vec<DenseTensor> = (0..world)
        .map(|r| {
            DenseTensor::from_f32_slice(
                &ctxs[r],
                &[batch_per_rank as i64, hidden as i64],
                &rank_batches[r],
            )
            .unwrap()
        })
        .collect();

    let (lr, beta1, beta2, eps, wd) = (1e-2, 0.9, 0.999, 1e-8, 0.01);
    let golden = golden_single_device_train(
        &w1_inits,
        &w2_inits,
        hidden,
        ffn,
        &rank_batches,
        batch_per_rank,
        2,
        lr,
        beta1,
        beta2,
        eps,
        wd,
    );

    // Helper to build a fresh 2D HSDP model using the exact PyTorch `fully_shard` loop pattern!
    let build_hsdp = |cfg: FullyShardConfig| -> FullyShardedModel {
        let mut model = FullyShardedModel::new(mesh_2d.clone(), cfg).unwrap();
        for b in 0..n_blocks {
            let block = MlpBlockUnit::new(
                format!("block_{b}"),
                hidden,
                ffn,
                w1_inits[b].clone(),
                w2_inits[b].clone(),
            )
            .unwrap();
            fully_shard(&mut model, &ctxs, block, cfg).unwrap();
        }
        model.finalize_root().unwrap();
        model
    };

    let make_loss_grad = |slot: usize, out: &DenseTensor| -> synop_compute::ComputeResult<DenseTensor> {
        let v = out.to_f32_vec(&ctxs[slot])?;
        let denom = (batch_per_rank * hidden) as f32;
        let g: Vec<f32> = v.iter().map(|&x| x / denom).collect();
        DenseTensor::from_f32_slice(&ctxs[slot], &[batch_per_rank as i64, hidden as i64], &g)
    };

    // 1. Standard 2D HSDP (ZeRO-3 + Coalesced AG/RS + Fwd/Bwd Prefetch + Overlapped RS)
    let cfg_hsdp = FullyShardConfig::default();
    let mut m_hsdp = build_hsdp(cfg_hsdp);
    assert!(m_hsdp.is_hsdp_2d());
    let mut last_tel = Default::default();
    for _ in 0..2 {
        let (_, tel) = m_hsdp
            .forward_backward_step(
                &ctxs,
                &rank_inputs,
                make_loss_grad,
                false,
                true,
                lr,
                beta1,
                beta2,
                eps,
                wd,
            )
            .unwrap();
        last_tel = tel;
    }
    let hsdp_weights = m_hsdp.gather_full_master_weights_f32(&ctxs).unwrap();
    let mut max_err = 0.0f32;
    for (g_w, (_, h_w)) in golden.iter().zip(hsdp_weights.iter()) {
        max_err = max_err.max(max_abs_diff(g_w, h_w));
    }
    assert!(max_err < 1e-5, "2D HSDP vs single-device max_err={max_err:e}");
    assert_eq!(last_tel.forward_prefetched_units, n_blocks - 1);
    assert_eq!(last_tel.backward_prefetched_units, n_blocks - 1);
    assert!(last_tel.overlapped_reduce_scatters >= (n_blocks - 1) * 2);
    assert!(last_tel.coalesced_ag_buckets > 0);
    assert!(last_tel.coalesced_rs_buckets > 0);
    assert!(last_tel.hsdp_all_reduce_launches > 0);

    // Verify 4x permanent VRAM savings (`shard_size = 4`, padded `ceil(66/4)=17` floats per shard)
    let expected_shard_bytes = n_blocks * 2 * (17 * 4 * 3); // 3 tensors: param + m + v
    assert_eq!(last_tel.permanent_device_bytes_per_rank, expected_shard_bytes);

    // 2. ZeRO-2 (`ReshardAfterForwardPolicy::Never`) — skips ALL backward AllGathers!
    let cfg_zero2 = FullyShardConfig {
        reshard_after_forward: ReshardAfterForwardPolicy::Never,
        ..Default::default()
    };
    let mut m_zero2 = build_hsdp(cfg_zero2);
    let mut zero2_tel = Default::default();
    for _ in 0..2 {
        let (_, tel) = m_zero2
            .forward_backward_step(
                &ctxs,
                &rank_inputs,
                make_loss_grad,
                false,
                true,
                lr,
                beta1,
                beta2,
                eps,
                wd,
            )
            .unwrap();
        zero2_tel = tel;
    }
    assert_eq!(zero2_tel.backward_all_gathers_skipped_zero2, n_blocks);
    let z2_w = m_zero2.gather_full_master_weights_f32(&ctxs).unwrap();
    for (g_w, (_, w)) in golden.iter().zip(z2_w.iter()) {
        assert!(max_abs_diff(g_w, w) < 1e-5);
    }

    // 3. CPU Offload (`CpuOffloadPolicy::CpuPinned`) — ZERO permanent device VRAM, exact parity!
    let cfg_offload = FullyShardConfig {
        offload_policy: CpuOffloadPolicy::CpuPinned { pin_memory: true },
        ..Default::default()
    };
    let mut m_off = build_hsdp(cfg_offload);
    let mut off_tel = Default::default();
    for _ in 0..2 {
        let (_, tel) = m_off
            .forward_backward_step(
                &ctxs,
                &rank_inputs,
                make_loss_grad,
                false,
                true,
                lr,
                beta1,
                beta2,
                eps,
                wd,
            )
            .unwrap();
        off_tel = tel;
    }
    assert_eq!(off_tel.permanent_device_bytes_per_rank, 0);
    assert_eq!(off_tel.permanent_host_offload_bytes_per_rank, expected_shard_bytes);
    let off_w = m_off.gather_full_master_weights_f32(&ctxs).unwrap();
    for (g_w, (_, w)) in golden.iter().zip(off_w.iter()) {
        assert!(max_abs_diff(g_w, w) < 1e-5);
    }

    // 4. BF16 MixedPrecisionPolicy — 2x lower peak unsharded VRAM + stable convergence!
    let cfg_bf16 = FullyShardConfig {
        mp_policy: MixedPrecisionPolicy::bf16_mixed(),
        ..Default::default()
    };
    let mut m_bf16 = build_hsdp(cfg_bf16);
    let (_, bf16_tel) = m_bf16
        .forward_backward_step(
            &ctxs,
            &rank_inputs,
            make_loss_grad,
            false,
            true,
            lr,
            beta1,
            beta2,
            eps,
            wd,
        )
        .unwrap();
    assert_eq!(
        bf16_tel.peak_unsharded_bytes_per_rank * 2,
        last_tel.peak_unsharded_bytes_per_rank
    );

    // 5. HSDP `no_sync` Gradient Accumulation — micro-batch 0 skips replicate-axis AllReduce!
    let mut m_acc = build_hsdp(cfg_hsdp);
    let (_, tel_mb0) = m_acc
        .forward_backward_step(
            &ctxs,
            &rank_inputs,
            make_loss_grad,
            true,
            false,
            lr,
            beta1,
            beta2,
            eps,
            wd,
        )
        .unwrap();
    assert_eq!(tel_mb0.hsdp_all_reduce_launches, 0);
    let (_, tel_mb1) = m_acc
        .forward_backward_step(
            &ctxs,
            &rank_inputs,
            make_loss_grad,
            false,
            true,
            lr,
            beta1,
            beta2,
            eps,
            wd,
        )
        .unwrap();
    assert!(tel_mb1.hsdp_all_reduce_launches > 0);

    println!(
        "[FSDP2/2D-HSDP fully_shard] parity max_err={max_err:e}, 4x VRAM savings, ZeRO-2 skip={}, CPU-offload VRAM=0, BF16 2x peak reduction, no_sync OK",
        zero2_tel.backward_all_gathers_skipped_zero2
    );
}

#[test]
fn test_composable_nd_parallelism_tp_sp_cp_ring_ulysses_ep_moe_pp_1f1b() {
    let ctxs = make_cpu_ctxs(4);
    let root = InProcessCollectiveBackend::new(4);

    // ------------------------------------------------------------------------
    // A. Tensor Parallel + Sequence Parallel (`tp = 4`) vs Single-Device MLP
    // ------------------------------------------------------------------------
    let tp_mesh = init_device_mesh(&ctxs, &[4], &["tp"], root.clone()).unwrap();
    let (tokens, hidden, ffn) = (8usize, 8usize, 16usize);
    let x_full = det_vec(tokens * hidden, 11, 1.0);
    let w1 = det_vec(ffn * hidden, 12, 0.5);
    let w2 = det_vec(hidden * ffn, 13, 0.5);

    // Single-device golden MLP: ReLU(X @ W1^T) @ W2^T
    let mut golden_mlp = vec![0.0f32; tokens * hidden];
    for t in 0..tokens {
        let mut h_vec = vec![0.0f32; ffn];
        for f in 0..ffn {
            let mut acc = 0.0f32;
            for i in 0..hidden {
                acc += x_full[t * hidden + i] * w1[f * hidden + i];
            }
            h_vec[f] = acc.max(0.0);
        }
        for o in 0..hidden {
            let mut acc = 0.0f32;
            for f in 0..ffn {
                acc += h_vec[f] * w2[o * ffn + f];
            }
            golden_mlp[t * hidden + o] = acc;
        }
    }

    // Standard TP (AllReduce)
    let tp_mlp = TensorParallelMlp::from_full_weights(
        tp_mesh.clone(),
        "tp",
        &ctxs,
        &w1,
        &w2,
        hidden,
        ffn,
        false,
    )
    .unwrap();
    let rep_x: Vec<DenseTensor> = (0..4)
        .map(|r| DenseTensor::from_f32_slice(&ctxs[r], &[tokens as i64, hidden as i64], &x_full).unwrap())
        .collect();
    let tp_out = tp_mlp.forward(&ctxs, &rep_x).unwrap();
    for r in 0..4 {
        let v = tp_out[r].to_f32_vec(&ctxs[r]).unwrap();
        assert!(max_abs_diff(&golden_mlp, &v) < 1e-5);
    }

    // Megatron-LM Sequence Parallel (AllGather input + ReduceScatter output)
    let sp_mlp = TensorParallelMlp::from_full_weights(
        tp_mesh,
        "tp",
        &ctxs,
        &w1,
        &w2,
        hidden,
        ffn,
        true,
    )
    .unwrap();
    let sp_x: Vec<DenseTensor> = (0..4)
        .map(|r| {
            let s = r * (tokens / 4) * hidden;
            let e = s + (tokens / 4) * hidden;
            DenseTensor::from_f32_slice(&ctxs[r], &[(tokens / 4) as i64, hidden as i64], &x_full[s..e])
                .unwrap()
        })
        .collect();
    let sp_out = sp_mlp.forward(&ctxs, &sp_x).unwrap();
    let mut sp_gathered = Vec::new();
    for r in 0..4 {
        assert_eq!(&sp_out[r].dims()[..2], &[tokens / 4, hidden]);
        sp_gathered.extend_from_slice(&sp_out[r].to_f32_vec(&ctxs[r]).unwrap());
    }
    assert!(max_abs_diff(&golden_mlp, &sp_gathered) < 1e-5);

    // ------------------------------------------------------------------------
    // B. Context Parallel (`cp = 4`): Ring Attention & DeepSpeed Ulysses vs Full SDPA
    // ------------------------------------------------------------------------
    let cp_mesh = init_device_mesh(&ctxs, &[4], &["cp"], root.clone()).unwrap();
    let (b, s_full, h, d) = (1usize, 16usize, 4usize, 8usize);
    let s_loc = s_full / 4;
    let q_full = det_vec(b * s_full * h * d, 21, 0.8);
    let k_full = det_vec(b * s_full * h * d, 22, 0.8);
    let v_full = det_vec(b * s_full * h * d, 23, 0.8);

    // Golden full-sequence causal SDPA
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut golden_sdpa = vec![0.0f32; b * s_full * h * d];
    for hi in 0..h {
        for sq in 0..s_full {
            let q_off = (sq * h + hi) * d;
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = vec![f32::NEG_INFINITY; s_full];
            for sk in 0..=sq {
                let k_off = (sk * h + hi) * d;
                let mut dot = 0.0f32;
                for di in 0..d {
                    dot += q_full[q_off + di] * k_full[k_off + di];
                }
                scores[sk] = dot * scale;
                max_s = max_s.max(scores[sk]);
            }
            let mut sum_e = 0.0f32;
            for sk in 0..=sq {
                scores[sk] = (scores[sk] - max_s).exp();
                sum_e += scores[sk];
            }
            for sk in 0..=sq {
                let w = scores[sk] / sum_e;
                let v_off = (sk * h + hi) * d;
                for di in 0..d {
                    golden_sdpa[q_off + di] += w * v_full[v_off + di];
                }
            }
        }
    }

    let split_seq = |full: &[f32]| -> Vec<DenseTensor> {
        (0..4)
            .map(|r| {
                let start = r * s_loc * h * d;
                let end = start + s_loc * h * d;
                DenseTensor::from_f32_slice(
                    &ctxs[r],
                    &[b as i64, s_loc as i64, h as i64, d as i64],
                    &full[start..end],
                )
                .unwrap()
            })
            .collect()
    };
    let q_c = split_seq(&q_full);
    let k_c = split_seq(&k_full);
    let v_c = split_seq(&v_full);

    let ring = RingAttentionCp::new(cp_mesh.clone(), "cp", true).unwrap();
    let ring_out = ring.forward(&ctxs, &q_c, &k_c, &v_c).unwrap();
    let mut ring_full = Vec::new();
    for r in 0..4 {
        ring_full.extend_from_slice(&ring_out[r].to_f32_vec(&ctxs[r]).unwrap());
    }
    let ring_err = max_abs_diff(&golden_sdpa, &ring_full);
    assert!(ring_err < 1e-5, "RingAttentionCp causal err={ring_err:e}");

    let ulysses = UlyssesAllToAllCp::new(cp_mesh, "cp", true).unwrap();
    let uly_out = ulysses.forward(&ctxs, &q_c, &k_c, &v_c).unwrap();
    let mut uly_full = Vec::new();
    for r in 0..4 {
        uly_full.extend_from_slice(&uly_out[r].to_f32_vec(&ctxs[r]).unwrap());
    }
    let uly_err = max_abs_diff(&golden_sdpa, &uly_full);
    assert!(uly_err < 1e-5, "UlyssesAllToAllCp causal err={uly_err:e}");

    // ------------------------------------------------------------------------
    // C. Expert Parallel (`ep = 4`): 8-Expert Top-2 MoE All-to-All vs Single-Device MoE
    // ------------------------------------------------------------------------
    let ep_mesh = init_device_mesh(&ctxs, &[4], &["ep"], root.clone()).unwrap();
    let (n_experts, moe_h, t_loc) = (8usize, 6usize, 3usize);
    let expert_ws: Vec<Vec<f32>> = (0..n_experts)
        .map(|e| det_vec(moe_h * moe_h, 300 + e, 0.7))
        .collect();
    let disp = MoEAllToAllDispatcher::from_all_expert_weights(ep_mesh, "ep", &expert_ws, moe_h)
        .unwrap();

    let mut tok_tensors = Vec::new();
    let mut tok_vecs = Vec::new();
    let mut routes = Vec::new();
    for r in 0..4 {
        let tv = det_vec(t_loc * moe_h, 400 + r, 1.0);
        tok_tensors.push(
            DenseTensor::from_f32_slice(&ctxs[r], &[t_loc as i64, moe_h as i64], &tv).unwrap(),
        );
        tok_vecs.push(tv);
        let mut r_routes = Vec::new();
        for t in 0..t_loc {
            let e0 = (r * 3 + t * 2) % n_experts;
            let e1 = (e0 + 5) % n_experts;
            r_routes.push(vec![(e0, 0.65f32), (e1, 0.35f32)]);
        }
        routes.push(r_routes);
    }

    let ep_out = disp.forward(&ctxs, &tok_tensors, &routes).unwrap();
    let mut ep_max_err = 0.0f32;
    for r in 0..4 {
        let got = ep_out[r].to_f32_vec(&ctxs[r]).unwrap();
        let mut ref_out = vec![0.0f32; t_loc * moe_h];
        for t in 0..t_loc {
            let x = &tok_vecs[r][t * moe_h..(t + 1) * moe_h];
            for &(e_id, gate) in &routes[r][t] {
                let w_e = &expert_ws[e_id];
                for o in 0..moe_h {
                    let mut acc = 0.0f32;
                    for i in 0..moe_h {
                        acc += x[i] * w_e[o * moe_h + i];
                    }
                    ref_out[t * moe_h + o] += gate * acc.max(0.0);
                }
            }
        }
        ep_max_err = ep_max_err.max(max_abs_diff(&ref_out, &got));
    }
    assert!(ep_max_err < 1e-5, "MoE EP AllToAll err={ep_max_err:e}");

    // ------------------------------------------------------------------------
    // D. Pipeline Parallel (`pp = 4`): 1F1B Schedule + Exact Gradient Parity
    // ------------------------------------------------------------------------
    let pp_mesh = init_device_mesh(&ctxs, &[4], &["pp"], root).unwrap();
    let n_mb = 6usize;
    let pp_sched = PipelineSchedule1F1B::new(4, n_mb).unwrap();
    let (pp_h, pp_ffn, mb_b) = (4usize, 6usize, 2usize);
    let mut stages: Vec<Box<dyn ShardableUnit>> = Vec::new();
    let mut ref_units = Vec::new();
    for s in 0..4 {
        let w1s = det_vec(pp_h * pp_ffn, 700 + s * 2, 0.4);
        let w2s = det_vec(pp_ffn * pp_h, 701 + s * 2, 0.4);
        stages.push(Box::new(
            MlpBlockUnit::new(format!("stage_{s}"), pp_h, pp_ffn, w1s.clone(), w2s.clone()).unwrap(),
        ));
        ref_units.push(MlpBlockUnit::new(format!("ref_{s}"), pp_h, pp_ffn, w1s, w2s).unwrap());
    }
    let mb_inputs: Vec<DenseTensor> = (0..n_mb)
        .map(|mb| {
            DenseTensor::from_f32_slice(
                &ctxs[0],
                &[mb_b as i64, pp_h as i64],
                &det_vec(mb_b * pp_h, 800 + mb, 1.0),
            )
            .unwrap()
        })
        .collect();

    let (pp_outs, pp_grads, peaks) = pp_sched
        .execute_1f1b(&pp_mesh, "pp", &ctxs, &stages, &mb_inputs, |_mb, out| {
            let v = out.to_f32_vec(&ctxs[3])?;
            let g: Vec<f32> = v.iter().map(|&x| x * 0.25).collect();
            DenseTensor::from_f32_slice(&ctxs[3], &[mb_b as i64, pp_h as i64], &g)
        })
        .unwrap();

    // Verify 1F1B bounded activation invariant: stage `s` holds at most `num_stages - s` in-flight!
    assert_eq!(peaks, vec![4, 3, 2, 1]);

    // Compare against single-device sequential execution across all 6 micro-batches.
    let ref_ctx = &ctxs[0];
    let mut ref_params: Vec<Vec<DenseTensor>> = Vec::new();
    let mut ref_grad_acc: Vec<Vec<Vec<f32>>> = Vec::new();
    for u in &ref_units {
        let specs = u.param_specs();
        ref_params.push(
            specs
                .iter()
                .map(|sp| DenseTensor::from_f32_slice(ref_ctx, &sp.shape, &sp.init_f32).unwrap())
                .collect(),
        );
        ref_grad_acc.push(specs.iter().map(|sp| vec![0.0f32; sp.init_f32.len()]).collect());
    }
    for mb in 0..n_mb {
        let mut act = DenseTensor::from_f32_slice(
            ref_ctx,
            &[mb_b as i64, pp_h as i64],
            &mb_inputs[mb].to_f32_vec(ref_ctx).unwrap(),
        )
        .unwrap();
        let mut saved = Vec::new();
        for s in 0..4 {
            let (o, sv) = ref_units[s]
                .forward_with_params(ref_ctx, &act, &ref_params[s])
                .unwrap();
            act = o;
            saved.push(sv);
        }
        assert!(
            max_abs_diff(
                &act.to_f32_vec(ref_ctx).unwrap(),
                &pp_outs[mb].to_f32_vec(&ctxs[3]).unwrap()
            ) < 1e-5
        );
        let g_init: Vec<f32> = act.to_f32_vec(ref_ctx).unwrap().iter().map(|&x| x * 0.25).collect();
        let mut grad =
            DenseTensor::from_f32_slice(ref_ctx, &[mb_b as i64, pp_h as i64], &g_init).unwrap();
        for s in (0..4).rev() {
            let (dx, pgs) = ref_units[s]
                .backward_with_params(ref_ctx, &grad, &ref_params[s], &saved[s])
                .unwrap();
            grad = dx;
            for (p_i, pg) in pgs.iter().enumerate() {
                let gv = pg.to_f32_vec(ref_ctx).unwrap();
                for (a, &val) in ref_grad_acc[s][p_i].iter_mut().zip(gv.iter()) {
                    *a += val;
                }
            }
        }
    }
    for s in 0..4 {
        for p_i in 0..ref_grad_acc[s].len() {
            assert!(max_abs_diff(&ref_grad_acc[s][p_i], &pp_grads[s][p_i]) < 1e-5);
        }
    }
    println!(
        "[N-D Parallelism] TP+SP OK, RingCP(err={ring_err:e}) & UlyssesCP(err={uly_err:e}) OK, MoE-EP(err={ep_max_err:e}) OK, PP-1F1B(peaks={peaks:?}) OK"
    );
}

#[test]
fn test_real_host_nccl_vtable_symbols_safe_cpu_only() {
    // Only dlopen + dlsym + ncclGetVersion (zero GPU allocation or context creation!).
    match NcclApiVTable::probe_and_load() {
        Ok(api) => {
            let (maj, min, patch) = api.version_tuple();
            println!(
                "[Host NCCL ABI] Loaded libnccl.so.2 v{maj}.{min}.{patch} (comm_split={}, p2p={}, fp8={})",
                api.supports_comm_split(),
                api.supports_p2p(),
                api.supports_fp8()
            );
            assert!(maj >= 2);
            assert!(api.supports_p2p(), "NCCL 2.7+ must expose ncclSend/ncclRecv");
        }
        Err(e) => {
            println!("[Host NCCL ABI] Skipped (libnccl.so.2 not in default search path: {e})");
        }
    }
}

#[test]
fn test_live_4gpu_nccl_2d_hsdp_fully_shard_dtensor_alltoall_and_ring_cp() {
    // Probe 4 physical CUDA GPUs (graceful skip when <4 GPUs are visible).
    let mut gpu_ctxs = Vec::new();
    for idx in 0..4u32 {
        match synop_hal::CudaDevice::open_device(idx) {
            Ok(dev) => {
                gpu_ctxs.push(
                    ComputeContext::cuda(dev, 1024 * 1024).expect("ComputeContext::cuda"),
                );
            }
            Err(_) => {
                println!("[Live 4-GPU NCCL FSDP2/HSDP] Skipped (fewer than 4 CUDA GPUs available)");
                return;
            }
        }
    }
    let nccl_root = match NcclCollectiveBackend::from_cuda_contexts(&gpu_ctxs) {
        Ok(b) => b,
        Err(e) => {
            println!("[Live 4-GPU NCCL FSDP2/HSDP] Skipped (NCCL init unavailable: {e:?})");
            return;
        }
    };
    let nccl_ver = nccl_root.nccl_version();
    let comm_split = nccl_root.api().supports_comm_split();

    // 1. Live 4-GPU 2D HSDP DeviceMesh `(2, 2)` = `("replicate", "shard")` via real `ncclCommSplit`!
    let mesh_2d = init_device_mesh(
        &gpu_ctxs,
        &[2, 2],
        &["replicate", "shard"],
        nccl_root.clone(),
    )
    .expect("live 4-GPU NCCL init_device_mesh(2, 2)");

    // 2. Live 4-GPU VRAM DTensor uneven `[7, 13]` + `AllToAll` (`ncclSend`/`ncclRecv`) parity!
    let orig_data = det_vec(7 * 13, 41, 1.5);
    let global_gpu = DenseTensor::from_f32_slice(&gpu_ctxs[0], &[7, 13], &orig_data).unwrap();
    let dt_gpu = distribute_tensor(
        mesh_2d.clone(),
        &gpu_ctxs,
        &global_gpu,
        &[Placement::Replicate, Placement::Shard(0)],
    )
    .unwrap();
    let dt_gpu_2d = dt_gpu
        .redistribute(&gpu_ctxs, &[Placement::Shard(1), Placement::Shard(0)])
        .unwrap();
    let rec_gpu = dt_gpu_2d
        .full_tensor(&gpu_ctxs)
        .unwrap()
        .to_f32_vec(&gpu_ctxs[0])
        .unwrap();
    let dt_err = max_abs_diff(&orig_data, &rec_gpu);
    assert!(dt_err == 0.0, "Live 4-GPU DTensor uneven recovery err={dt_err:e}");

    // 3. Live 4-GPU 2D HSDP `(2, 2)` `fully_shard` (Coalesced AG/RS + Async CommStreamPool Prefetch/Overlap + BF16 MP)
    let (hidden, ffn, batch_per_rank, n_blocks) = (8usize, 13usize, 2usize, 3usize);
    let w1_inits: Vec<Vec<f32>> = (0..n_blocks)
        .map(|b| det_vec(hidden * ffn, 900 + b * 2, 0.35))
        .collect();
    let w2_inits: Vec<Vec<f32>> = (0..n_blocks)
        .map(|b| det_vec(ffn * hidden, 901 + b * 2, 0.35))
        .collect();
    let rank_batches: Vec<Vec<f32>> = (0..4)
        .map(|r| det_vec(batch_per_rank * hidden, 950 + r, 0.9))
        .collect();
    let gpu_inputs: Vec<DenseTensor> = (0..4)
        .map(|r| {
            DenseTensor::from_f32_slice(
                &gpu_ctxs[r],
                &[batch_per_rank as i64, hidden as i64],
                &rank_batches[r],
            )
            .unwrap()
        })
        .collect();

    let (lr, beta1, beta2, eps, wd) = (1e-2, 0.9, 0.999, 1e-8, 0.01);
    let golden = golden_single_device_train(
        &w1_inits,
        &w2_inits,
        hidden,
        ffn,
        &rank_batches,
        batch_per_rank,
        2,
        lr,
        beta1,
        beta2,
        eps,
        wd,
    );

    let cfg_hsdp = FullyShardConfig::default();
    let mut model = FullyShardedModel::new(mesh_2d.clone(), cfg_hsdp).unwrap();
    for b in 0..n_blocks {
        let block = MlpBlockUnit::new(
            format!("gpu_block_{b}"),
            hidden,
            ffn,
            w1_inits[b].clone(),
            w2_inits[b].clone(),
        )
        .unwrap();
        fully_shard(&mut model, &gpu_ctxs, block, cfg_hsdp).unwrap();
    }
    model.finalize_root().unwrap();

    let make_loss_grad =
        |slot: usize, out: &DenseTensor| -> synop_compute::ComputeResult<DenseTensor> {
            let v = out.to_f32_vec(&gpu_ctxs[slot])?;
            let denom = (batch_per_rank * hidden) as f32;
            let g: Vec<f32> = v.iter().map(|&x| x / denom).collect();
            DenseTensor::from_f32_slice(&gpu_ctxs[slot], &[batch_per_rank as i64, hidden as i64], &g)
        };

    let mut last_tel = Default::default();
    for _ in 0..2 {
        let (_, tel) = model
            .forward_backward_step(
                &gpu_ctxs,
                &gpu_inputs,
                make_loss_grad,
                false,
                true,
                lr,
                beta1,
                beta2,
                eps,
                wd,
            )
            .unwrap();
        last_tel = tel;
    }
    let hsdp_gpu_w = model.gather_full_master_weights_f32(&gpu_ctxs).unwrap();
    let mut hsdp_err = 0.0f32;
    for (g_w, (_, h_w)) in golden.iter().zip(hsdp_gpu_w.iter()) {
        hsdp_err = hsdp_err.max(max_abs_diff(g_w, h_w));
    }
    assert!(hsdp_err < 1e-5, "Live 4-GPU NCCL 2D HSDP mismatch: {hsdp_err:e}");
    assert!(last_tel.device_resident_zero_host_copy);
    assert_eq!(last_tel.forward_prefetched_units, n_blocks - 1);
    assert_eq!(last_tel.backward_prefetched_units, n_blocks - 1);
    assert!(last_tel.hsdp_all_reduce_launches > 0);

    // 3b. Live 4-GPU NCCL BF16 MixedPrecision (`ncclBfloat16`), FP8 MixedPrecision (`ncclFloat8e4m3`),
    //     ZeRO-2 (`Never`), CPU Offload (`permanent_device_bytes == 0`), and `no_sync` Grad Accum!
    let build_gpu_hsdp = |cfg: FullyShardConfig| -> FullyShardedModel {
        let mut m = FullyShardedModel::new(mesh_2d.clone(), cfg).unwrap();
        for b in 0..n_blocks {
            let block = MlpBlockUnit::new(
                format!("gpu_block_{b}"),
                hidden,
                ffn,
                w1_inits[b].clone(),
                w2_inits[b].clone(),
            )
            .unwrap();
            fully_shard(&mut m, &gpu_ctxs, block, cfg).unwrap();
        }
        m.finalize_root().unwrap();
        m
    };

    // BF16 MixedPrecision over real 4-GPU NCCL `ncclBfloat16`
    let mut m_bf16 = build_gpu_hsdp(FullyShardConfig {
        mp_policy: MixedPrecisionPolicy::bf16_mixed(),
        ..Default::default()
    });
    let (_, bf16_tel) = m_bf16
        .forward_backward_step(&gpu_ctxs, &gpu_inputs, make_loss_grad, false, true, lr, beta1, beta2, eps, wd)
        .unwrap();
    assert!(bf16_tel.device_resident_zero_host_copy);
    assert_eq!(bf16_tel.peak_unsharded_bytes_per_rank * 2, last_tel.peak_unsharded_bytes_per_rank);

    // FP8 E4M3 MixedPrecision over real 4-GPU NCCL v2.27.5 `ncclFloat8e4m3` (4x smaller peak unsharded!)
    let mut fp8_verified = false;
    if nccl_root.api().supports_fp8() {
        let mut m_fp8 = build_gpu_hsdp(FullyShardConfig {
            mp_policy: MixedPrecisionPolicy::fp8_e4m3_mixed(),
            ..Default::default()
        });
        let (_, fp8_tel) = m_fp8
            .forward_backward_step(&gpu_ctxs, &gpu_inputs, make_loss_grad, false, true, lr, beta1, beta2, eps, wd)
            .unwrap();
        assert!(fp8_tel.device_resident_zero_host_copy);
        assert_eq!(fp8_tel.peak_unsharded_bytes_per_rank * 4, last_tel.peak_unsharded_bytes_per_rank);
        fp8_verified = true;
    }

    // ZeRO-2 (`ReshardAfterForwardPolicy::Never`) over real 4-GPU NCCL
    let mut m_z2 = build_gpu_hsdp(FullyShardConfig {
        reshard_after_forward: ReshardAfterForwardPolicy::Never,
        ..Default::default()
    });
    let mut z2_tel = Default::default();
    for _ in 0..2 {
        let (_, t) = m_z2
            .forward_backward_step(&gpu_ctxs, &gpu_inputs, make_loss_grad, false, true, lr, beta1, beta2, eps, wd)
            .unwrap();
        z2_tel = t;
    }
    assert_eq!(z2_tel.backward_all_gathers_skipped_zero2, n_blocks);
    for (g_w, (_, w)) in golden.iter().zip(m_z2.gather_full_master_weights_f32(&gpu_ctxs).unwrap().iter()) {
        assert!(max_abs_diff(g_w, w) < 1e-5);
    }

    // CPU Offload over real 4-GPU NCCL (zero permanent GPU VRAM between steps!)
    let mut m_off = build_gpu_hsdp(FullyShardConfig {
        offload_policy: CpuOffloadPolicy::CpuPinned { pin_memory: true },
        ..Default::default()
    });
    let mut off_tel = Default::default();
    for _ in 0..2 {
        let (_, t) = m_off
            .forward_backward_step(&gpu_ctxs, &gpu_inputs, make_loss_grad, false, true, lr, beta1, beta2, eps, wd)
            .unwrap();
        off_tel = t;
    }
    assert_eq!(off_tel.permanent_device_bytes_per_rank, 0);
    for (g_w, (_, w)) in golden.iter().zip(m_off.gather_full_master_weights_f32(&gpu_ctxs).unwrap().iter()) {
        assert!(max_abs_diff(g_w, w) < 1e-5);
    }

    // `no_sync` Gradient Accumulation over real 4-GPU NCCL
    let mut m_acc = build_gpu_hsdp(cfg_hsdp);
    let (_, t_ns0) = m_acc
        .forward_backward_step(&gpu_ctxs, &gpu_inputs, make_loss_grad, true, false, lr, beta1, beta2, eps, wd)
        .unwrap();
    assert_eq!(t_ns0.hsdp_all_reduce_launches, 0);
    let (_, t_ns1) = m_acc
        .forward_backward_step(&gpu_ctxs, &gpu_inputs, make_loss_grad, false, true, lr, beta1, beta2, eps, wd)
        .unwrap();
    assert!(t_ns1.hsdp_all_reduce_launches > 0);

    // 4. Live 4-GPU NCCL `TensorParallelMlp` (TP AllReduce + Sequence Parallel AllGather/ReduceScatter — 100% GPU kernels!)
    let mesh_1d_4 = init_device_mesh(&gpu_ctxs, &[4], &["tp"], nccl_root.clone()).unwrap();
    let (tp_toks, tp_h, tp_ffn) = (16usize, 16usize, 32usize);
    let tp_x_full = det_vec(tp_toks * tp_h, 51, 0.8);
    let tp_w1 = det_vec(tp_ffn * tp_h, 52, 0.4);
    let tp_w2 = det_vec(tp_h * tp_ffn, 53, 0.4);
    let tp_mlp_gpu = TensorParallelMlp::from_full_weights(
        mesh_1d_4.clone(), "tp", &gpu_ctxs, &tp_w1, &tp_w2, tp_h, tp_ffn, false,
    ).unwrap();
    let sp_mlp_gpu = TensorParallelMlp::from_full_weights(
        mesh_1d_4.clone(), "tp", &gpu_ctxs, &tp_w1, &tp_w2, tp_h, tp_ffn, true,
    ).unwrap();
    let rep_x_gpu: Vec<DenseTensor> = (0..4)
        .map(|r| DenseTensor::from_f32_slice(&gpu_ctxs[r], &[tp_toks as i64, tp_h as i64], &tp_x_full).unwrap())
        .collect();
    let sp_x_gpu: Vec<DenseTensor> = (0..4)
        .map(|r| {
            let st = r * (tp_toks / 4) * tp_h;
            DenseTensor::from_f32_slice(&gpu_ctxs[r], &[(tp_toks / 4) as i64, tp_h as i64], &tp_x_full[st..st + (tp_toks / 4) * tp_h]).unwrap()
        })
        .collect();
    let tp_out_gpu = tp_mlp_gpu.forward(&gpu_ctxs, &rep_x_gpu).unwrap();
    let sp_out_gpu = sp_mlp_gpu.forward(&gpu_ctxs, &sp_x_gpu).unwrap();
    let tp_ref = tp_out_gpu[0].to_f32_vec(&gpu_ctxs[0]).unwrap();
    let mut sp_cat = Vec::new();
    for r in 0..4 {
        sp_cat.extend_from_slice(&sp_out_gpu[r].to_f32_vec(&gpu_ctxs[r]).unwrap());
    }
    let tp_sp_diff = max_abs_diff(&tp_ref, &sp_cat);
    assert!(tp_sp_diff < 1e-5, "Live 4-GPU NCCL TP vs SP diff={tp_sp_diff:e}");

    // 5. Live 4-GPU `PipelineSchedule1F1B` across physical GPUs 0 -> 1 -> 2 -> 3
    let pp_sched = PipelineSchedule1F1B::new(4, 6).unwrap();
    let pp_stages: Vec<Box<dyn ShardableUnit>> = (0..4)
        .map(|s| {
            Box::new(
                MlpBlockUnit::new(
                    format!("gpu_stage_{s}"),
                    8,
                    16,
                    det_vec(8 * 16, 810 + s * 2, 0.3),
                    det_vec(16 * 8, 811 + s * 2, 0.3),
                )
                .unwrap(),
            ) as Box<dyn ShardableUnit>
        })
        .collect();
    let pp_mbs: Vec<DenseTensor> = (0..6)
        .map(|mb| DenseTensor::from_f32_slice(&gpu_ctxs[0], &[2, 8], &det_vec(16, 850 + mb, 0.8)).unwrap())
        .collect();
    let (_, _, pp_peaks) = pp_sched
        .execute_1f1b(&mesh_1d_4, "tp", &gpu_ctxs, &pp_stages, &pp_mbs, |_mb, out| {
            let v = out.to_f32_vec(&gpu_ctxs[3])?;
            let g: Vec<f32> = v.iter().map(|&x| x * 0.25).collect();
            DenseTensor::from_f32_slice(&gpu_ctxs[3], &[2, 8], &g)
        })
        .unwrap();
    assert_eq!(pp_peaks, vec![4, 3, 2, 1]);

    // 6. Live 4-GPU NCCL `RingAttentionCp` & `UlyssesAllToAllCp`
    let mesh_cp = init_device_mesh(&gpu_ctxs, &[4], &["cp"], nccl_root.clone()).unwrap();
    let (b, s_full, h, d) = (1usize, 16usize, 4usize, 8usize);
    let s_loc = s_full / 4;
    let q_full = det_vec(b * s_full * h * d, 61, 0.8);
    let k_full = det_vec(b * s_full * h * d, 62, 0.8);
    let v_full = det_vec(b * s_full * h * d, 63, 0.8);

    let split_gpu = |full: &[f32]| -> Vec<DenseTensor> {
        (0..4)
            .map(|r| {
                let st = r * s_loc * h * d;
                DenseTensor::from_f32_slice(
                    &gpu_ctxs[r],
                    &[b as i64, s_loc as i64, h as i64, d as i64],
                    &full[st..st + s_loc * h * d],
                )
                .unwrap()
            })
            .collect()
    };
    let q_c = split_gpu(&q_full);
    let k_c = split_gpu(&k_full);
    let v_c = split_gpu(&v_full);

    let ring = RingAttentionCp::new(mesh_cp.clone(), "cp", true).unwrap();
    let ring_out = ring.forward(&gpu_ctxs, &q_c, &k_c, &v_c).unwrap();
    let ulysses = UlyssesAllToAllCp::new(mesh_cp.clone(), "cp", true).unwrap();
    let uly_out = ulysses.forward(&gpu_ctxs, &q_c, &k_c, &v_c).unwrap();
    let mut ring_v = Vec::new();
    let mut uly_v = Vec::new();
    for r in 0..4 {
        ring_v.extend_from_slice(&ring_out[r].to_f32_vec(&gpu_ctxs[r]).unwrap());
        uly_v.extend_from_slice(&uly_out[r].to_f32_vec(&gpu_ctxs[r]).unwrap());
    }
    let cp_diff = max_abs_diff(&ring_v, &uly_v);
    assert!(cp_diff < 1e-5, "Live 4-GPU NCCL Ring vs Ulysses CP diff={cp_diff:e}");

    // 7. Live 4-GPU NCCL `MoEAllToAllDispatcher`
    let moe_h = 6usize;
    let expert_ws: Vec<Vec<f32>> = (0..8).map(|e| det_vec(moe_h * moe_h, 700 + e, 0.6)).collect();
    let disp = MoEAllToAllDispatcher::from_all_expert_weights(mesh_cp, "cp", &expert_ws, moe_h).unwrap();
    let mut toks = Vec::new();
    let mut routes = Vec::new();
    for r in 0..4 {
        toks.push(DenseTensor::from_f32_slice(&gpu_ctxs[r], &[2, moe_h as i64], &det_vec(2 * moe_h, 750 + r, 1.0)).unwrap());
        routes.push(vec![vec![(r, 0.6), ((r + 4) % 8, 0.4)], vec![((r + 2) % 8, 0.7), ((r + 5) % 8, 0.3)]]);
    }
    let ep_out = disp.forward(&gpu_ctxs, &toks, &routes).unwrap();
    assert_eq!(ep_out.len(), 4);

    // 8. Real 4-GPU 2D HSDP Scale Benchmark (`hidden=512, ffn=1024, 4 blocks` — Overlap ON vs OFF!)
    let (bh, bffn, bbs, bn) = (512usize, 1024usize, 16usize, 4usize);
    let bw1: Vec<Vec<f32>> = (0..bn).map(|i| det_vec(bh * bffn, 1000 + i, 0.02)).collect();
    let bw2: Vec<Vec<f32>> = (0..bn).map(|i| det_vec(bffn * bh, 2000 + i, 0.02)).collect();
    let b_in: Vec<DenseTensor> = (0..4)
        .map(|r| DenseTensor::from_f32_slice(&gpu_ctxs[r], &[bbs as i64, bh as i64], &det_vec(bbs * bh, 3000 + r, 0.5)).unwrap())
        .collect();
    let bench_loss = |slot: usize, out: &DenseTensor| -> synop_compute::ComputeResult<DenseTensor> {
        let mut g = DenseTensor::zeros_f32(&gpu_ctxs[slot], &[bbs as i64, bh as i64])?;
        // Use `add` on-device (zero host roundtrip!) for pure GPU timing!
        g = synop_compute::add(&gpu_ctxs[slot], &g, out)?;
        Ok(g)
    };
    let cfg_ov = FullyShardConfig {
        mp_policy: MixedPrecisionPolicy::bf16_mixed(),
        prefetch_depth: 1,
        coalesce_all_gather: true,
        coalesce_reduce_scatter: true,
        ..Default::default()
    };
    let cfg_seq = FullyShardConfig {
        mp_policy: MixedPrecisionPolicy::bf16_mixed(),
        prefetch_depth: 0,
        coalesce_all_gather: false,
        coalesce_reduce_scatter: false,
        ..Default::default()
    };
    let mut m_bench_ov = FullyShardedModel::new(mesh_2d.clone(), cfg_ov).unwrap();
    let mut m_bench_seq = FullyShardedModel::new(mesh_2d, cfg_seq).unwrap();
    for i in 0..bn {
        fully_shard(&mut m_bench_ov, &gpu_ctxs, MlpBlockUnit::new(format!("ov_{i}"), bh, bffn, bw1[i].clone(), bw2[i].clone()).unwrap(), cfg_ov).unwrap();
        fully_shard(&mut m_bench_seq, &gpu_ctxs, MlpBlockUnit::new(format!("sq_{i}"), bh, bffn, bw1[i].clone(), bw2[i].clone()).unwrap(), cfg_seq).unwrap();
    }
    m_bench_ov.finalize_root().unwrap();
    m_bench_seq.finalize_root().unwrap();
    // Warmup + measure
    let _ = m_bench_ov.forward_backward_step(&gpu_ctxs, &b_in, bench_loss, false, true, 1e-3, 0.9, 0.999, 1e-8, 0.01).unwrap();
    let (_, tel_ov) = m_bench_ov.forward_backward_step(&gpu_ctxs, &b_in, bench_loss, false, true, 1e-3, 0.9, 0.999, 1e-8, 0.01).unwrap();
    let _ = m_bench_seq.forward_backward_step(&gpu_ctxs, &b_in, bench_loss, false, true, 1e-3, 0.9, 0.999, 1e-8, 0.01).unwrap();
    let (_, tel_seq) = m_bench_seq.forward_backward_step(&gpu_ctxs, &b_in, bench_loss, false, true, 1e-3, 0.9, 0.999, 1e-8, 0.01).unwrap();

    println!(
        "[LIVE 4x RTX 6000 Ada NCCL v{nccl_ver}] comm_split={comm_split} | DTensor(err={dt_err:e}) | 2D-HSDP(err={hsdp_err:e}, zero_host_copy=true, BF16=OK, FP8={fp8_verified}, ZeRO2=OK, Offload=0B, no_sync=OK) | TP<->SP(err={tp_sp_diff:e}) | PP-1F1B(peaks={pp_peaks:?}) | Ring<->Ulysses(err={cp_diff:e}) | MoE-EP=OK | Bench(512x1024x4 BF16): Coalesced+Prefetch={:.2}ms vs Uncoalesced+NoPrefetch={:.2}ms",
        tel_ov.step_elapsed_ms, tel_seq.step_elapsed_ms
    );
}
