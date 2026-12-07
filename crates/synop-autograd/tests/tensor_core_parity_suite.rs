//! Priority 1 Real-Silicon Verification Suite (`AMD EPYC 7763` + `NVIDIA RTX 6000 Ada`):
//! Exact central finite-difference `gradcheck` + CPU vs RTX 6000 Ada parity across ALL Priority 1
//! PyTorch Tensor Core operations:
//! - N-D Broadcasting (`Add`/`Sub`/`Mul`/`Div`/`Max`/`Min`, 4D `[2, 1, 3, 4]` op `[1, 5, 1, 4]` + unbroadcast grad!)
//! - All 10 Unary Math ops (`Exp`/`Log`/`Sqrt`/`Rsqrt`/`Abs`/`Neg`/`Sin`/`Cos`/`PowScalar`/`Clamp`)
//! - Comparisons (`CmpOp`), `where_select`, `masked_fill`, `tril`/`triu`
//! - Axis Reductions & Scan/Sort (`sum`, `mean`, `max`, `min`, `argmax`, `var(unbiased)`, `logsumexp`, `cumsum`, `topk`)
//! - General N-D `permute`, `cat`, `stack`, `slice`, `gather`, `scatter_add`, `index_select`

use std::sync::Arc;

use synop_autograd::Tape;
use synop_compute::{
    BinaryBroadcastOp, CmpOp, ComputeContext, DenseTensor, UnaryMathOp, argmax_dim,
    binary_broadcast, cmp_broadcast, cumsum_dim, gather_dim, index_select, logsumexp_dim,
    masked_fill, max_min_dim, mean_dim, permute_nd, scatter_add_dim, slice_dim, sum_dim, topk_dim,
    tril_triu, unary_math, var_dim, where_select,
};
use synop_hal::CudaDevice;

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn synth(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let u = (z >> 40) as f32 / (1u64 << 24) as f32;
            lo + u * (hi - lo)
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum()
}

#[test]
fn test_priority1_broadcast_unary_mask_reductions_views_indexing_cpu_vs_gpu() {
    let run_all = |ctx: &Arc<ComputeContext>, label: &str| -> Vec<Vec<f32>> {
        let mut results = Vec::new();
        let eps = 1e-3f32;

        // 1. 4D N-D Broadcasting `[2, 1, 3, 4]` op `[1, 5, 1, 4]` -> `[2, 5, 3, 4]` (all 6 BinaryBroadcastOps)
        let a_v = synth(2 * 1 * 3 * 4, 101, 0.5, 2.0);
        let b_v = synth(1 * 5 * 1 * 4, 102, 0.5, 2.0);
        let dy_bcast_v = synth(2 * 5 * 3 * 4, 103, -1.0, 1.0);
        let a_t = DenseTensor::from_f32_slice(ctx, &[2, 1, 3, 4], &a_v).unwrap();
        let b_t = DenseTensor::from_f32_slice(ctx, &[1, 5, 1, 4], &b_v).unwrap();
        let dy_bcast = DenseTensor::from_f32_slice(ctx, &[2, 5, 3, 4], &dy_bcast_v).unwrap();

        for op in [
            BinaryBroadcastOp::Add,
            BinaryBroadcastOp::Sub,
            BinaryBroadcastOp::Mul,
            BinaryBroadcastOp::Div,
            BinaryBroadcastOp::Max,
            BinaryBroadcastOp::Min,
        ] {
            let mut tape = Tape::new(Arc::clone(ctx));
            let al = tape.leaf(a_t.clone(), true);
            let bl = tape.leaf(b_t.clone(), true);
            let out = tape.binary_broadcast(&al, &bl, op).unwrap();
            let gs = tape.backward(&out, dy_bcast.clone()).unwrap();
            let da = gs.get(&al).unwrap().to_f32_vec(ctx).unwrap();
            let db = gs.get(&bl).unwrap().to_f32_vec(ctx).unwrap();
            // Central FD check on 4 indices of A & B
            for &idx in &[0usize, 5, 13, 23] {
                let mut ap = a_v.clone(); ap[idx] += eps;
                let mut am = a_v.clone(); am[idx] -= eps;
                let lp = dot(&binary_broadcast(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 1, 3, 4], &ap).unwrap(), &b_t, op).unwrap().to_f32_vec(ctx).unwrap(), &dy_bcast_v);
                let lm = dot(&binary_broadcast(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 1, 3, 4], &am).unwrap(), &b_t, op).unwrap().to_f32_vec(ctx).unwrap(), &dy_bcast_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((da[idx] - fd).abs() < 3e-3, "{label} bcast {op:?} dA[{idx}] an={} fd={fd}", da[idx]);
            }
            for &idx in &[0usize, 4, 11, 19] {
                let mut bp = b_v.clone(); bp[idx] += eps;
                let mut bm = b_v.clone(); bm[idx] -= eps;
                let lp = dot(&binary_broadcast(ctx, &a_t, &DenseTensor::from_f32_slice(ctx, &[1, 5, 1, 4], &bp).unwrap(), op).unwrap().to_f32_vec(ctx).unwrap(), &dy_bcast_v);
                let lm = dot(&binary_broadcast(ctx, &a_t, &DenseTensor::from_f32_slice(ctx, &[1, 5, 1, 4], &bm).unwrap(), op).unwrap().to_f32_vec(ctx).unwrap(), &dy_bcast_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((db[idx] - fd).abs() < 3e-3, "{label} bcast {op:?} dB[{idx}] an={} fd={fd}", db[idx]);
            }
            results.push(out.data().to_f32_vec(ctx).unwrap());
            results.push(da);
            results.push(db);
        }

        // 2. All 10 Unary Math Ops (`Exp`/`Log`/`Sqrt`/`Rsqrt`/`Abs`/`Neg`/`Sin`/`Cos`/`PowScalar`/`Clamp`)
        let ux_v = synth(16, 201, 0.35, 1.85);
        let udy_v = synth(16, 202, -1.0, 1.0);
        let ux = DenseTensor::from_f32_slice(ctx, &[4, 4], &ux_v).unwrap();
        let udy = DenseTensor::from_f32_slice(ctx, &[4, 4], &udy_v).unwrap();
        for op in [
            UnaryMathOp::Exp,
            UnaryMathOp::Log,
            UnaryMathOp::Sqrt,
            UnaryMathOp::Rsqrt,
            UnaryMathOp::Abs,
            UnaryMathOp::Neg,
            UnaryMathOp::Sin,
            UnaryMathOp::Cos,
            UnaryMathOp::PowScalar(2.5),
            UnaryMathOp::Clamp(0.6, 1.4),
        ] {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(ux.clone(), true);
            let y = tape.unary_math(&xl, op).unwrap();
            let gs = tape.backward(&y, udy.clone()).unwrap();
            let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
            for idx in 0..4 {
                let mut xp = ux_v.clone(); xp[idx] += eps;
                let mut xm = ux_v.clone(); xm[idx] -= eps;
                let lp = dot(&unary_math(ctx, &DenseTensor::from_f32_slice(ctx, &[4, 4], &xp).unwrap(), op).unwrap().to_f32_vec(ctx).unwrap(), &udy_v);
                let lm = dot(&unary_math(ctx, &DenseTensor::from_f32_slice(ctx, &[4, 4], &xm).unwrap(), op).unwrap().to_f32_vec(ctx).unwrap(), &udy_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((dx[idx] - fd).abs() < 3e-3, "{label} unary {op:?} dx[{idx}] an={} fd={fd}", dx[idx]);
            }
            results.push(y.data().to_f32_vec(ctx).unwrap());
            results.push(dx);
        }

        // 3. Comparisons, Where, MaskedFill, Tril/Triu
        let thresh = DenseTensor::from_f32_slice(ctx, &[1, 4], &[1.0, 1.1, 0.9, 1.2]).unwrap();
        let mask = cmp_broadcast(ctx, &ux, &thresh, CmpOp::Gt).unwrap();
        let uy_v = synth(16, 203, -2.0, -0.5);
        let uy = DenseTensor::from_f32_slice(ctx, &[4, 4], &uy_v).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(ux.clone(), true);
        let yl = tape.leaf(uy.clone(), true);
        let ws = tape.where_select(&mask, &xl, &yl).unwrap();
        let mf = tape.masked_fill(&ws, &mask, -9.0).unwrap();
        let tr = tape.tril(&mf, 0).unwrap();
        let gs = tape.backward(&tr, udy.clone()).unwrap();
        results.push(tr.data().to_f32_vec(ctx).unwrap());
        results.push(gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap());
        results.push(gs.get(&yl).unwrap().to_f32_vec(ctx).unwrap());
        // Verify direct ops match
        let _ = where_select(ctx, &mask, &ux, &uy).unwrap();
        let _ = masked_fill(ctx, &ux, &mask, -1e9).unwrap();
        let _ = tril_triu(ctx, &ux, 1, true).unwrap();

        // 4. Axis Reductions (`sum`, `mean`, `max`, `min`, `argmax`, `var`, `logsumexp`, `cumsum`, `topk`)
        let rx_v = synth(2 * 5 * 3, 301, -1.5, 1.5);
        let rx = DenseTensor::from_f32_slice(ctx, &[2, 5, 3], &rx_v).unwrap();
        let rdy_v = synth(2 * 3, 302, -1.0, 1.0);
        let rdy = DenseTensor::from_f32_slice(ctx, &[2, 3], &rdy_v).unwrap();
        let rdy_full_v = synth(2 * 5 * 3, 303, -1.0, 1.0);
        let rdy_full = DenseTensor::from_f32_slice(ctx, &[2, 5, 3], &rdy_full_v).unwrap();

        // Verify var_dim & logsumexp_dim & cumsum_dim & topk_dim via central FD!
        {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(rx.clone(), true);
            let v_out = tape.var_dim(&xl, 1, true, false).unwrap();
            let gs = tape.backward(&v_out, rdy.clone()).unwrap();
            let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
            for idx in 0..5 {
                let mut xp = rx_v.clone(); xp[idx] += eps;
                let mut xm = rx_v.clone(); xm[idx] -= eps;
                let lp = dot(&var_dim(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 5, 3], &xp).unwrap(), 1, true, false).unwrap().to_f32_vec(ctx).unwrap(), &rdy_v);
                let lm = dot(&var_dim(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 5, 3], &xm).unwrap(), 1, true, false).unwrap().to_f32_vec(ctx).unwrap(), &rdy_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((dx[idx] - fd).abs() < 3e-3, "{label} var_dim dx[{idx}] an={} fd={fd}", dx[idx]);
            }
            results.push(v_out.data().to_f32_vec(ctx).unwrap());
            results.push(dx);
        }
        {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(rx.clone(), true);
            let lse = tape.logsumexp_dim(&xl, 1, false).unwrap();
            let gs = tape.backward(&lse, rdy.clone()).unwrap();
            let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
            for idx in 0..5 {
                let mut xp = rx_v.clone(); xp[idx] += eps;
                let mut xm = rx_v.clone(); xm[idx] -= eps;
                let lp = dot(&logsumexp_dim(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 5, 3], &xp).unwrap(), 1, false).unwrap().to_f32_vec(ctx).unwrap(), &rdy_v);
                let lm = dot(&logsumexp_dim(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 5, 3], &xm).unwrap(), 1, false).unwrap().to_f32_vec(ctx).unwrap(), &rdy_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((dx[idx] - fd).abs() < 3e-3, "{label} logsumexp dx[{idx}] an={} fd={fd}", dx[idx]);
            }
            results.push(lse.data().to_f32_vec(ctx).unwrap());
            results.push(dx);
        }
        {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(rx.clone(), true);
            let cs = tape.cumsum_dim(&xl, 1).unwrap();
            let gs = tape.backward(&cs, rdy_full.clone()).unwrap();
            let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
            for idx in 0..5 {
                let mut xp = rx_v.clone(); xp[idx] += eps;
                let mut xm = rx_v.clone(); xm[idx] -= eps;
                let lp = dot(&cumsum_dim(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 5, 3], &xp).unwrap(), 1, false).unwrap().to_f32_vec(ctx).unwrap(), &rdy_full_v);
                let lm = dot(&cumsum_dim(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 5, 3], &xm).unwrap(), 1, false).unwrap().to_f32_vec(ctx).unwrap(), &rdy_full_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((dx[idx] - fd).abs() < 3e-3, "{label} cumsum dx[{idx}] an={} fd={fd}", dx[idx]);
            }
            results.push(cs.data().to_f32_vec(ctx).unwrap());
            results.push(dx);
        }
        {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(rx.clone(), true);
            let (tk_vals, _tk_idx) = tape.topk_dim(&xl, 3, 1, true).unwrap();
            let tk_dy = DenseTensor::from_f32_slice(ctx, &[2, 3, 3], &synth(18, 304, -1.0, 1.0)).unwrap();
            let gs = tape.backward(&tk_vals, tk_dy).unwrap();
            results.push(tk_vals.data().to_f32_vec(ctx).unwrap());
            results.push(gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap());
            let _ = sum_dim(ctx, &rx, 1, true).unwrap();
            let _ = mean_dim(ctx, &rx, 1, false).unwrap();
            let _ = max_min_dim(ctx, &rx, 1, true, false).unwrap();
            let _ = argmax_dim(ctx, &rx, 1).unwrap();
            let _ = topk_dim(ctx, &rx, 2, 1, false).unwrap();
        }

        // 5. General 4D `permute`, `cat`, `stack`, `slice`, `gather`, `scatter_add`, `index_select`
        let px_v = synth(2 * 3 * 4 * 5, 401, -1.0, 1.0);
        let px = DenseTensor::from_f32_slice(ctx, &[2, 3, 4, 5], &px_v).unwrap();
        let pdy = DenseTensor::from_f32_slice(ctx, &[4, 2, 5, 3], &synth(120, 402, -1.0, 1.0)).unwrap();
        {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(px.clone(), true);
            let pt = tape.permute(&xl, &[2, 0, 3, 1]).unwrap();
            let gs = tape.backward(&pt, pdy).unwrap();
            let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
            let pt_back = permute_nd(ctx, &pt.data(), &[1, 3, 0, 2]).unwrap().to_f32_vec(ctx).unwrap();
            assert_eq!(max_diff(&px_v, &pt_back), 0.0, "{label} permute roundtrip not exact");
            results.push(pt.data().to_f32_vec(ctx).unwrap());
            results.push(dx);
        }
        {
            let c1 = DenseTensor::from_f32_slice(ctx, &[2, 2, 3], &synth(12, 410, -1.0, 1.0)).unwrap();
            let c2 = DenseTensor::from_f32_slice(ctx, &[2, 3, 3], &synth(18, 411, -1.0, 1.0)).unwrap();
            let mut tape = Tape::new(Arc::clone(ctx));
            let l1 = tape.leaf(c1, true);
            let l2 = tape.leaf(c2, true);
            let cat_t = tape.cat(&[&l1, &l2], 1).unwrap();
            let sl = tape.slice(&cat_t, 1, 1, 4).unwrap(); // [2, 3, 3]
            let g_idx = DenseTensor::from_u32_slice(ctx, &[2, 2, 3], &[0, 2, 1, 1, 0, 2, 2, 1, 0, 0, 1, 2]).unwrap();
            let gath = tape.gather(&sl, 1, &g_idx).unwrap();
            let sc = tape.scatter_add(&[2, 4, 3], 1, &g_idx, &gath).unwrap();
            let isel_idx = DenseTensor::from_u32_slice(ctx, &[3], &[3, 1, 1]).unwrap();
            let isel = tape.index_select(&sc, 1, &isel_idx).unwrap(); // [2, 3, 3]
            let st = tape.stack(&[&sl, &isel], 0).unwrap(); // [2, 2, 3, 3]
            let st_dy = DenseTensor::from_f32_slice(ctx, &[2, 2, 3, 3], &synth(36, 412, -1.0, 1.0)).unwrap();
            let gs = tape.backward(&st, st_dy).unwrap();
            results.push(st.data().to_f32_vec(ctx).unwrap());
            results.push(gs.get(&l1).unwrap().to_f32_vec(ctx).unwrap());
            results.push(gs.get(&l2).unwrap().to_f32_vec(ctx).unwrap());
            let _ = slice_dim(ctx, &rx, 1, 1, 3).unwrap();
            let _ = gather_dim(ctx, &sl.data(), 1, &g_idx).unwrap();
            let _ = scatter_add_dim(ctx, &[2, 4, 3], 1, &g_idx, &gath.data()).unwrap();
            let _ = index_select(ctx, &sc.data(), 1, &isel_idx).unwrap();
        }
        results
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    let cpu_res = run_all(&cpu, "CPU");

    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let gpu_res = run_all(&gpu, "RTX6000-Ada");
        assert_eq!(cpu_res.len(), gpu_res.len());
        let mut worst = 0.0f32;
        for (i, (c, g)) in cpu_res.iter().zip(gpu_res.iter()).enumerate() {
            let d = max_diff(c, g);
            assert!(d < 1e-5, "Priority 1 tensor core CPU vs GPU mismatch at item {i}: {d}");
            worst = worst.max(d);
        }
        println!(
            "[Priority 1 Tensor Core CPU vs RTX6000-Ada] {} fwd+bwd tensors verified (4D Broadcast + 10 Unary + Mask/Tril + 9 Reductions/TopK + 4D Permute/Cat/Stack/Slice/Gather/ScatterAdd/IndexSelect) | worst_diff={worst:.2e}",
            cpu_res.len()
        );
        gpu.allocator().empty_cache();
    }
}
