//! Priority 3A & 3B Real-Silicon Verification Suite (`AMD EPYC 7763` + `NVIDIA RTX 6000 Ada`):
//! 1. Vision Extensions: `Upsample2d` (`Nearest`/`Bilinear`), `PixelShuffle`/`PixelUnshuffle`,
//!    `InstanceNorm2d`, `BatchNorm1d` (2D/3D), `Pad2d` (`Zero`/`Reflection`/`Replication`),
//!    `Dropout2d` (`0.00e0` CPU==GPU), `DropPath` (`0.00e0` CPU==GPU) + central FD gradcheck.
//! 2. Multi-threaded Prefetching `DataLoader`: `TensorDataset`, `SequentialSampler`, `RandomSampler`,
//!    `WeightedRandomSampler`, deterministic `DataLoaderCursor` mid-epoch resume, and live GPU training!

use std::sync::Arc;

use synop_autograd::{AdamW, AdamWConfig, Tape};
use synop_compute::{
    ComputeContext, DenseTensor, InterpolateMode, PadMode, interpolate_2d, pad_2d,
};
use synop_hal::CudaDevice;
use synop_nn::{
    BatchNorm1d, DataLoader, DropPath, Dropout2d, ForwardCtx, InstanceNorm2d, Linear, Module,
    Pad2d, PixelShuffle, PixelUnshuffle, RandomSampler, SequentialSampler, SplitMix64,
    TensorDataset, UnaryModule, Upsample2d, WeightedRandomSampler,
};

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
fn test_priority3_vision_ext_gradcheck_and_cpu_vs_gpu_parity() {
    let x_v = synth(2 * 4 * 3 * 4, 801, -1.0, 1.0);
    let dy_up_v = synth(2 * 4 * 6 * 8, 802, -1.0, 1.0);
    let dy_pad_v = synth(2 * 4 * 5 * 7, 803, -1.0, 1.0);
    let dy_same_v = synth(2 * 4 * 3 * 4, 804, -1.0, 1.0);
    let eps = 1e-3f32;

    let run = |ctx: &Arc<ComputeContext>, label: &str| -> Vec<Vec<f32>> {
        let mut outs = Vec::new();
        let x = DenseTensor::from_f32_slice(ctx, &[2, 4, 3, 4], &x_v).unwrap();
        let dy_up = DenseTensor::from_f32_slice(ctx, &[2, 4, 6, 8], &dy_up_v).unwrap();
        let dy_pad = DenseTensor::from_f32_slice(ctx, &[2, 4, 5, 7], &dy_pad_v).unwrap();
        let dy_same = DenseTensor::from_f32_slice(ctx, &[2, 4, 3, 4], &dy_same_v).unwrap();

        // 1. Upsample2d (Nearest + Bilinear align_corners=false/true) + central FD gradcheck
        for &(mode, align) in &[
            (InterpolateMode::Nearest, false),
            (InterpolateMode::Bilinear, false),
            (InterpolateMode::Bilinear, true),
        ] {
            let mut up = Upsample2d::new([6, 8], mode, align);
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(x.clone(), true);
            let mut leaves = Vec::new();
            let y = up.forward_train(&mut tape, &xl, ForwardCtx::train(0), &mut leaves).unwrap();
            let gs = tape.backward(&y, dy_up.clone()).unwrap();
            let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
            for idx in 0..6 {
                let mut xp = x_v.clone(); xp[idx] += eps;
                let mut xm = x_v.clone(); xm[idx] -= eps;
                let lp = dot(&interpolate_2d(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 4, 3, 4], &xp).unwrap(), [6, 8], mode, align).unwrap().to_f32_vec(ctx).unwrap(), &dy_up_v);
                let lm = dot(&interpolate_2d(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 4, 3, 4], &xm).unwrap(), [6, 8], mode, align).unwrap().to_f32_vec(ctx).unwrap(), &dy_up_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((dx[idx] - fd).abs() < 3e-3, "{label} interp {mode:?} dx[{idx}] an={} fd={fd}", dx[idx]);
            }
            outs.push(y.data().to_f32_vec(ctx).unwrap());
            outs.push(dx);
        }

        // 2. PixelShuffle(2) <-> PixelUnshuffle(2) exact invertibility & autograd!
        let mut ps = PixelShuffle::new(2);
        let mut pus = PixelUnshuffle::new(2);
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x.clone(), true);
        let mut leaves = Vec::new();
        let shuf = ps.forward_train(&mut tape, &xl, ForwardCtx::train(0), &mut leaves).unwrap();
        assert_eq!(&shuf.data().dims()[..4], &[2, 1, 6, 8]);
        let rt = pus.forward_train(&mut tape, &shuf, ForwardCtx::train(0), &mut leaves).unwrap();
        assert_eq!(max_diff(&x_v, &rt.data().to_f32_vec(ctx).unwrap()), 0.0);
        let gs = tape.backward(&rt, dy_same.clone()).unwrap();
        assert_eq!(max_diff(&dy_same_v, &gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap()), 0.0);
        outs.push(shuf.data().to_f32_vec(ctx).unwrap());

        // 3. Pad2d (Zero / Reflection / Replication) + central FD gradcheck
        let pad = [1usize, 2, 1, 1]; // left=1, right=2 -> W+3=7; top=1, bottom=1 -> H+2=5
        for mode in [PadMode::Zero, PadMode::Reflection, PadMode::Replication] {
            let mut pm = Pad2d { pad, mode };
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(x.clone(), true);
            let mut leaves = Vec::new();
            let y = pm.forward_train(&mut tape, &xl, ForwardCtx::train(0), &mut leaves).unwrap();
            let gs = tape.backward(&y, dy_pad.clone()).unwrap();
            let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
            for idx in 0..6 {
                let mut xp = x_v.clone(); xp[idx] += eps;
                let mut xm = x_v.clone(); xm[idx] -= eps;
                let lp = dot(&pad_2d(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 4, 3, 4], &xp).unwrap(), pad, mode).unwrap().to_f32_vec(ctx).unwrap(), &dy_pad_v);
                let lm = dot(&pad_2d(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 4, 3, 4], &xm).unwrap(), pad, mode).unwrap().to_f32_vec(ctx).unwrap(), &dy_pad_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((dx[idx] - fd).abs() < 3e-3, "{label} pad {mode:?} dx[{idx}] an={} fd={fd}", dx[idx]);
            }
            outs.push(y.data().to_f32_vec(ctx).unwrap());
            outs.push(dx);
        }

        // 4. InstanceNorm2d & BatchNorm1d (3D)
        let mut inorm = InstanceNorm2d::new(ctx, 4, 1e-5).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x.clone(), true);
        let mut leaves = Vec::new();
        let yi = inorm.forward_train(&mut tape, &xl, ForwardCtx::train(0), &mut leaves).unwrap();
        let gs = tape.backward(&yi, dy_same.clone()).unwrap();
        outs.push(yi.data().to_f32_vec(ctx).unwrap());
        outs.push(gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap());

        let mut bn1 = BatchNorm1d::new(ctx, 4, 0.1, 1e-5).unwrap();
        let x3 = x.reshape(&[2, 4, 12]).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x3, true);
        let mut leaves = Vec::new();
        let yb = bn1.forward_train(&mut tape, &xl, ForwardCtx::train(0), &mut leaves).unwrap();
        let gs = tape.backward(&yb, dy_same.reshape(&[2, 4, 12]).unwrap()).unwrap();
        outs.push(yb.data().to_f32_vec(ctx).unwrap());
        outs.push(gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap());

        // 5. Spatial Dropout2d & DropPath (bit-exact Philox CPU == GPU!)
        let mut d2d = Dropout2d::new(0.5);
        let mut dp = DropPath::new(0.5);
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x.clone(), true);
        let mut leaves = Vec::new();
        let yd = d2d.forward_train(&mut tape, &xl, ForwardCtx::train(777), &mut leaves).unwrap();
        let ydp = dp.forward_train(&mut tape, &yd, ForwardCtx::train(888), &mut leaves).unwrap();
        let gs = tape.backward(&ydp, dy_same.clone()).unwrap();
        outs.push(ydp.data().to_f32_vec(ctx).unwrap());
        outs.push(gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap());

        outs
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    let c = run(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let g = run(&gpu, "RTX6000-Ada");
        let mut worst = 0.0f32;
        for (i, (cv, gv)) in c.iter().zip(g.iter()).enumerate() {
            let d = max_diff(cv, gv);
            assert!(d < 1e-5, "Priority 3A VisionExt CPU vs GPU mismatch at {i}: {d}");
            worst = worst.max(d);
        }
        // Spatial Dropout2d + DropPath (last 2 entries) must be BIT-EXACT 0.00e0!
        assert_eq!(max_diff(&c[c.len() - 2], &g[g.len() - 2]), 0.0);
        assert_eq!(max_diff(&c[c.len() - 1], &g[g.len() - 1]), 0.0);
        println!(
            "[Priority 3A VisionExt CPU vs RTX6000-Ada] {} tensors verified (Interpolate/PixelShuffle/Pad2d/InstanceNorm2d/BatchNorm1d/Dropout2d/DropPath) | worst_diff={worst:.2e} | Dropout2d/DropPath=0.00e0",
            c.len()
        );
        gpu.allocator().empty_cache();
    }
}

#[test]
fn test_priority3_multithreaded_dataloader_cursor_resume_and_live_gpu_training() {
    let n = 64usize;
    let feat_dim = 8usize;
    let tgt_dim = 4usize;
    let feats = synth(n * feat_dim, 901, -1.0, 1.0);
    // Deterministic linear ground truth y = W*x so DataLoader training converges cleanly
    let w_gt = synth(tgt_dim * feat_dim, 902, -0.5, 0.5);
    let mut tgts = vec![0.0f32; n * tgt_dim];
    for s in 0..n {
        for o in 0..tgt_dim {
            let mut acc = 0.0f32;
            for i in 0..feat_dim {
                acc += feats[s * feat_dim + i] * w_gt[o * feat_dim + i];
            }
            tgts[s * tgt_dim + o] = acc;
        }
    }

    let ds = Arc::new(TensorDataset::new(feats, tgts, feat_dim, tgt_dim));

    // 1. Verify SequentialSampler, RandomSampler & WeightedRandomSampler
    let seq_dl = DataLoader::new(ds.clone(), Arc::new(SequentialSampler), 16, false, 2);
    assert_eq!(seq_dl.iter_epoch(0).count(), 4);

    let w_sampler = Arc::new(WeightedRandomSampler {
        weights: (0..n).map(|i| if i == 0 { 1000.0 } else { 0.001 }).collect(),
        num_samples: 32,
        seed: 42,
    });
    let w_dl = DataLoader::new(ds.clone(), w_sampler, 16, false, 2);
    assert_eq!(w_dl.iter_epoch(0).count(), 2);

    // 2. Verify deterministic mid-epoch `DataLoaderCursor` resume == BIT-EXACT batches!
    let rand_dl = DataLoader::new(ds.clone(), Arc::new(RandomSampler { seed: 2026 }), 16, false, 2);
    let full_epoch: Vec<_> = rand_dl.iter_epoch(3).collect();
    assert_eq!(full_epoch.len(), 4);

    let mut iter_a = rand_dl.iter_epoch(3);
    let b0 = iter_a.next().unwrap();
    let b1 = iter_a.next().unwrap();
    let saved_cursor = iter_a.cursor();
    drop(iter_a);
    let resumed: Vec<_> = rand_dl.iter_from(saved_cursor).collect();
    assert_eq!(resumed.len(), 2);
    assert_eq!(b0.features, full_epoch[0].features);
    assert_eq!(b1.features, full_epoch[1].features);
    assert_eq!(resumed[0].features, full_epoch[2].features);
    assert_eq!(resumed[1].features, full_epoch[3].features);

    // 3. Live GPU (or CPU) training loop fed directly by multi-threaded prefetching `DataLoader`!
    let ctx = if let Some(cuda_dev) = pick_best_cuda_device() {
        ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap()
    } else {
        ComputeContext::cpu(8).unwrap()
    };
    let mut rng = SplitMix64::new(0xDA7A_10AD);
    let mut model = Linear::new_with_bias(&ctx, feat_dim, tgt_dim, &mut rng).unwrap();
    let mut opt = AdamW::new(Arc::clone(&ctx), &model.param_refs(), AdamWConfig { lr: 5e-2, ..Default::default() }).unwrap();
    let (mut first_loss, mut last_loss) = (0.0f32, 0.0f32);
    for epoch in 0..10 {
        for batch in rand_dl.iter_epoch(epoch) {
            let xb = DenseTensor::from_f32_slice(&ctx, &[batch.batch_size as i64, feat_dim as i64], &batch.features).unwrap();
            let yb = DenseTensor::from_f32_slice(&ctx, &[batch.batch_size as i64, tgt_dim as i64], &batch.targets).unwrap();
            let mut tape = Tape::new(Arc::clone(&ctx));
            let xl = tape.leaf(xb, false);
            let mut leaves = Vec::new();
            let pred = model.forward_train(&mut tape, &xl, &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&pred, &yb).unwrap();
            if epoch == 0 && batch.batch_idx == 0 { first_loss = loss; }
            last_loss = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = model.param_muts();
            opt.step(&mut pmuts, &grefs).unwrap();
        }
    }
    assert!(last_loss < first_loss * 0.05, "DataLoader live training failed: {first_loss} -> {last_loss}");
    println!(
        "[Priority 3B Multi-Thread DataLoader] Cursor resume=BIT-EXACT | 10-epoch live MSE: {first_loss:.4} -> {last_loss:.6}"
    );
    ctx.allocator().empty_cache();
}
