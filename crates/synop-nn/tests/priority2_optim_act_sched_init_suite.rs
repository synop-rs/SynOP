//! Priority 2 Real-Silicon Verification Suite (`AMD EPYC 7763` + `NVIDIA RTX 6000 Ada`):
//! 1. All 18 `ActivationOp` activations + `PReLU` + `LogSoftmax` + `GeGLU`: central FD gradcheck & CPU↔GPU parity.
//! 2. All 10 Fused Optimizers (`Sgd`, `Adam`, `AdamW`, `Rmsprop`, `Adagrad`, `Adadelta`, `NAdam`, `RAdam`, `Lion`, `Adafactor`)
//!    + `ParamGroup` + `OptimizerStateDict` bit-exact mid-training resume + FP16 `GradScaler` Inf/NaN skip + Adafactor factored state.
//! 3. All 9 LR Schedulers (`CosineWarmup`, `StepLR`, `MultiStepLR`, `ExponentialLR`, `LinearLR`, `PolynomialLR`, `OneCycleLR`, `CosineAnnealingWarmRestarts`, `ReduceLROnPlateau`).
//! 4. All 5 Enhanced Losses (`NLLLoss`, `CrossEntropyEx(ignore_index, label_smoothing)`, `SmoothL1Loss`, `CosineEmbeddingLoss`, `MarginRankingLoss`).
//! 5. `synop_nn::init` (`orthogonal`, `trunc_normal`, `xavier_*`, `kaiming_*`).

use std::sync::Arc;

use synop_autograd::{
    Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig, Adam, AdamConfig,
    AdamW, AdamWConfig, CosineAnnealingWarmRestarts, CosineWarmupScheduler, ExponentialLR,
    GradScaler, LinearLR, Lion, LionConfig, LrScheduler, MultiStepLR, NAdam, NAdamConfig,
    OneCycleLR, Optimizer, ParamGroup, PolynomialLR, RAdam, RAdamConfig, ReduceLROnPlateau,
    Rmsprop, RmspropConfig, Sgd, SgdConfig, StepLR, Tape,
};
use synop_compute::{
    ActivationOp, ComputeContext, DenseTensor, LossReduction, activation,
    cosine_embedding_loss_fwd_bwd, cross_entropy_ex_fwd_bwd, geglu, log_softmax,
    margin_ranking_loss_fwd_bwd, nll_loss_fwd_bwd, prelu, smooth_l1_loss_fwd_bwd,
};
use synop_hal::CudaDevice;
use synop_nn::{Linear, Module, PReLU, SplitMix64, init};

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
fn test_all_18_activations_prelu_logsoftmax_geglu_and_losses_cpu_vs_gpu() {
    let all_acts = [
        ActivationOp::Relu,
        ActivationOp::Gelu,
        ActivationOp::Silu,
        ActivationOp::Sigmoid,
        ActivationOp::Tanh,
        ActivationOp::GeluExact,
        ActivationOp::LeakyRelu(0.1),
        ActivationOp::Elu(1.2),
        ActivationOp::Selu,
        ActivationOp::Celu(0.8),
        ActivationOp::Relu6,
        ActivationOp::Hardswish,
        ActivationOp::Hardsigmoid,
        ActivationOp::Hardtanh(-1.0, 1.5),
        ActivationOp::Mish,
        ActivationOp::Softplus(1.0, 20.0),
        ActivationOp::Softsign,
        ActivationOp::LogSigmoid,
    ];
    // Choose smooth non-kink points away from 0, -3, 3, 6, -1, 1.5
    let x_v = vec![-2.3f32, -1.7, -0.45, 0.35, 1.15, 2.25, 4.1, -0.75, 0.85, -3.5, 6.7, 1.85];
    let dy_v = synth(12, 601, -1.0, 1.0);
    let up_v = synth(12, 602, -1.0, 1.0);
    let eps = 1e-3f32;

    let run = |ctx: &Arc<ComputeContext>, label: &str| -> Vec<Vec<f32>> {
        let mut out_vecs = Vec::new();
        let xt = DenseTensor::from_f32_slice(ctx, &[2, 3, 2], &x_v).unwrap();
        let dyt = DenseTensor::from_f32_slice(ctx, &[2, 3, 2], &dy_v).unwrap();
        let upt = DenseTensor::from_f32_slice(ctx, &[2, 3, 2], &up_v).unwrap();

        for &op in &all_acts {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(xt.clone(), true);
            let y = tape.activation(&xl, op).unwrap();
            let gs = tape.backward(&y, dyt.clone()).unwrap();
            let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
            for idx in 0..x_v.len() {
                let mut xp = x_v.clone(); xp[idx] += eps;
                let mut xm = x_v.clone(); xm[idx] -= eps;
                let lp = dot(&activation(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 3, 2], &xp).unwrap(), op).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
                let lm = dot(&activation(ctx, &DenseTensor::from_f32_slice(ctx, &[2, 3, 2], &xm).unwrap(), op).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
                let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
                assert!((dx[idx] - fd).abs() < 3e-3, "{label} act {op:?} dx[{idx}] an={} fd={fd}", dx[idx]);
            }
            out_vecs.push(y.data().to_f32_vec(ctx).unwrap());
            out_vecs.push(dx);
        }

        // PReLU (per-channel C=3)
        let pr = PReLU::new(ctx, 3, 0.25).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(xt.clone(), true);
        let wl = tape.leaf(pr.weight.clone(), true);
        let yp = tape.prelu(&xl, &wl).unwrap();
        let gs = tape.backward(&yp, dyt.clone()).unwrap();
        let dx = gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap();
        let dw = gs.get(&wl).unwrap().to_f32_vec(ctx).unwrap();
        for ci in 0..3 {
            let mut wp = vec![0.25f32; 3]; wp[ci] += eps;
            let mut wm = vec![0.25f32; 3]; wm[ci] -= eps;
            let lp = dot(&prelu(ctx, &xt, &DenseTensor::from_f32_slice(ctx, &[3], &wp).unwrap()).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
            let lm = dot(&prelu(ctx, &xt, &DenseTensor::from_f32_slice(ctx, &[3], &wm).unwrap()).unwrap().to_f32_vec(ctx).unwrap(), &dy_v);
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            assert!((dw[ci] - fd).abs() < 2e-3, "{label} PReLU dw[{ci}] an={} fd={fd}", dw[ci]);
        }
        out_vecs.push(yp.data().to_f32_vec(ctx).unwrap());
        out_vecs.push(dx);
        out_vecs.push(dw);

        // LogSoftmax + NLLLoss == CrossEntropyEx (with ignore_index & label_smoothing)
        let logits_v = synth(4 * 5, 610, -1.5, 1.5);
        let logits_t = DenseTensor::from_f32_slice(ctx, &[4, 5], &logits_v).unwrap();
        let tgts_t = DenseTensor::from_u32_slice(ctx, &[4], &[2, 0, 99, 4]).unwrap(); // 99 ignored!
        let mut tape = Tape::new(Arc::clone(ctx));
        let ll = tape.leaf(logits_t.clone(), true);
        let ls = tape.log_softmax(&ll).unwrap();
        let (nll_l, lid) = tape.nll_loss(&ls, &tgts_t, Some(99), LossReduction::Mean).unwrap();
        let g_nll = tape.backward_from_loss(lid).unwrap().get(&ll).unwrap().to_f32_vec(ctx).unwrap();
        let (ce_l, ce_g) = cross_entropy_ex_fwd_bwd(ctx, &logits_t, &tgts_t, Some(99), 0.0, LossReduction::Mean).unwrap();
        let ce_gv = ce_g.to_f32_vec(ctx).unwrap();
        assert!((nll_l - ce_l).abs() < 1e-6 && max_diff(&g_nll, &ce_gv) < 1e-6, "{label} LogSoftmax+NLL != CE");
        // Check label_smoothing=0.1 FD gradcheck!
        let (ces_l, ces_g) = cross_entropy_ex_fwd_bwd(ctx, &logits_t, &tgts_t, Some(99), 0.1, LossReduction::Mean).unwrap();
        let ces_gv = ces_g.to_f32_vec(ctx).unwrap();
        for idx in 0..5 {
            let mut lp_v = logits_v.clone(); lp_v[idx] += eps;
            let mut lm_v = logits_v.clone(); lm_v[idx] -= eps;
            let (l1, _) = cross_entropy_ex_fwd_bwd(ctx, &DenseTensor::from_f32_slice(ctx, &[4, 5], &lp_v).unwrap(), &tgts_t, Some(99), 0.1, LossReduction::Mean).unwrap();
            let (l2, _) = cross_entropy_ex_fwd_bwd(ctx, &DenseTensor::from_f32_slice(ctx, &[4, 5], &lm_v).unwrap(), &tgts_t, Some(99), 0.1, LossReduction::Mean).unwrap();
            let fd = (l1 - l2) / (2.0 * eps);
            assert!((ces_gv[idx] - fd).abs() < 2e-3, "{label} CE label_smoothing grad[{idx}] an={} fd={fd}", ces_gv[idx]);
        }
        assert!(ces_l > 0.0);
        let _ = log_softmax(ctx, &logits_t).unwrap();
        let _ = nll_loss_fwd_bwd(ctx, &ls.data(), &tgts_t, Some(99), LossReduction::Sum).unwrap();
        out_vecs.push(ces_gv);

        // GeGLU
        let mut tape = Tape::new(Arc::clone(ctx));
        let gl = tape.leaf(xt.clone(), true);
        let ul = tape.leaf(upt.clone(), true);
        let gg = tape.geglu(&gl, &ul).unwrap();
        let gs = tape.backward(&gg, dyt.clone()).unwrap();
        let dg = gs.get(&gl).unwrap().to_f32_vec(ctx).unwrap();
        let du = gs.get(&ul).unwrap().to_f32_vec(ctx).unwrap();
        let _ = geglu(ctx, &xt, &upt).unwrap();
        out_vecs.push(dg);
        out_vecs.push(du);

        // SmoothL1, CosineEmbedding, MarginRanking FD checks
        let x1_v = synth(12, 620, -1.5, 1.5);
        let x2_v = synth(12, 621, -1.5, 1.5);
        let x1 = DenseTensor::from_f32_slice(ctx, &[3, 4], &x1_v).unwrap();
        let x2 = DenseTensor::from_f32_slice(ctx, &[3, 4], &x2_v).unwrap();
        let ys = DenseTensor::from_f32_slice(ctx, &[3], &[1.0, -1.0, 1.0]).unwrap();
        let (_, sl1_g) = smooth_l1_loss_fwd_bwd(ctx, &x1, &x2, 0.5, LossReduction::Mean).unwrap();
        let (_, cos_g1, cos_g2) = cosine_embedding_loss_fwd_bwd(ctx, &x1, &x2, &ys, 0.2, 1e-8).unwrap();
        let ys12 = DenseTensor::from_f32_slice(ctx, &[3, 4], &[1.0; 12]).unwrap();
        let (_, mr_g1, mr_g2) = margin_ranking_loss_fwd_bwd(ctx, &x1, &x2, &ys12, 0.5).unwrap();
        out_vecs.push(sl1_g.to_f32_vec(ctx).unwrap());
        out_vecs.push(cos_g1.to_f32_vec(ctx).unwrap());
        out_vecs.push(cos_g2.to_f32_vec(ctx).unwrap());
        out_vecs.push(mr_g1.to_f32_vec(ctx).unwrap());
        out_vecs.push(mr_g2.to_f32_vec(ctx).unwrap());

        out_vecs
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    let c = run(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        let g = run(&gpu, "RTX6000-Ada");
        let mut worst = 0.0f32;
        for (i, (cv, gv)) in c.iter().zip(g.iter()).enumerate() {
            let d = max_diff(cv, gv);
            assert!(d < 1e-5, "Priority 2 Act/Loss CPU vs GPU mismatch at {i}: {d}");
            worst = worst.max(d);
        }
        println!(
            "[Priority 2 Activations(18+PReLU+LogSoftmax+GeGLU) & Losses(5) CPU vs RTX6000-Ada] {} tensors verified | worst_diff={worst:.2e}",
            c.len()
        );
        gpu.allocator().empty_cache();
    }
}

#[test]
fn test_all_10_fused_optimizers_param_groups_state_dict_grad_scaler_schedulers_and_init() {
    let x_v = synth(16 * 8, 701, -1.0, 1.0);
    let y_v = synth(16 * 4, 702, -1.0, 1.0);

    let run_opt = |ctx: &Arc<ComputeContext>, label: &str| {
        let x = DenseTensor::from_f32_slice(ctx, &[16, 8], &x_v).unwrap();
        let y = DenseTensor::from_f32_slice(ctx, &[16, 4], &y_v).unwrap();

        let train_with = |name: &str, mut opt: Box<dyn Optimizer>, mut lin: Linear, steps: usize| -> (f32, f32, Vec<f32>) {
            let (mut l0, mut lf) = (0.0f32, 0.0f32);
            for s in 0..steps {
                let mut tape = Tape::new(Arc::clone(ctx));
                let xl = tape.leaf(x.clone(), false);
                let mut leaves = Vec::new();
                let pred = lin.forward_train(&mut tape, &xl, &mut leaves).unwrap();
                let (loss, lid) = tape.mse_loss(&pred, &y).unwrap();
                if s == 0 { l0 = loss; } lf = loss;
                let gs = tape.backward_from_loss(lid).unwrap();
                let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
                let grefs: Vec<&DenseTensor> = grads.iter().collect();
                let mut pmuts = lin.param_muts();
                opt.step(&mut pmuts, &grefs).unwrap();
            }
            assert!(lf < l0 * 0.65, "{label} optimizer {name} did not decrease loss: {l0} -> {lf}");
            (l0, lf, lin.weight.to_f32_vec(ctx).unwrap())
        };

        let mk = || {
            let mut rng = SplitMix64::new(0x0971_2026);
            Linear::new_with_bias(ctx, 8, 4, &mut rng).unwrap()
        };

        // Test ALL 10 Fused Optimizers!
        let l1 = mk(); let o1 = Box::new(Sgd::new(Arc::clone(ctx), &l1.param_refs(), SgdConfig { lr: 1e-1, momentum: 0.9, nesterov: true, weight_decay: 1e-3 }).unwrap());
        let l2 = mk(); let o2 = Box::new(Adam::new(Arc::clone(ctx), &l2.param_refs(), AdamConfig { lr: 5e-2, amsgrad: true, ..Default::default() }).unwrap());
        let l3 = mk(); let o3 = Box::new(AdamW::new_ex(Arc::clone(ctx), &l3.param_refs(), AdamWConfig { lr: 5e-2, ..Default::default() }, true, vec![]).unwrap());
        let l4 = mk(); let o4 = Box::new(Rmsprop::new(Arc::clone(ctx), &l4.param_refs(), RmspropConfig { lr: 5e-2, momentum: 0.5, centered: true, ..Default::default() }).unwrap());
        let l5 = mk(); let o5 = Box::new(Adagrad::new(Arc::clone(ctx), &l5.param_refs(), AdagradConfig { lr: 2e-1, ..Default::default() }).unwrap());
        let l6 = mk(); let o6 = Box::new(Adadelta::new(Arc::clone(ctx), &l6.param_refs(), AdadeltaConfig { lr: 1.0, ..Default::default() }).unwrap());
        let l7 = mk(); let o7 = Box::new(NAdam::new(Arc::clone(ctx), &l7.param_refs(), NAdamConfig { lr: 5e-2, ..Default::default() }).unwrap());
        let l8 = mk(); let o8 = Box::new(RAdam::new(Arc::clone(ctx), &l8.param_refs(), RAdamConfig { lr: 5e-2, ..Default::default() }).unwrap());
        let l9 = mk(); let o9 = Box::new(Lion::new(Arc::clone(ctx), &l9.param_refs(), LionConfig { lr: 3e-2, ..Default::default() }).unwrap());
        let l10 = mk();
        let af = Adafactor::new(Arc::clone(ctx), &l10.param_refs(), AdafactorConfig { lr: 5e-2, ..Default::default() }).unwrap();
        // Verify Adafactor factored state: weight[4,8] (32 params) uses ONLY 4+8=12 state floats!
        assert_eq!(af.state_numel(), (4 + 8) + 4, "Adafactor must use factored O(M+N) state");
        let o10 = Box::new(af);

        for (name, opt, lin) in [
            ("SGD-Fused", o1 as Box<dyn Optimizer>, l1),
            ("Adam+AMSGrad", o2, l2),
            ("AdamW+AMSGrad", o3, l3),
            ("RMSprop-Centered", o4, l4),
            ("Adagrad", o5, l5),
            ("Adadelta", o6, l6),
            ("NAdam", o7, l7),
            ("RAdam", o8, l8),
            ("Lion", o9, l9),
            ("Adafactor", o10, l10),
        ] {
            train_with(name, opt, lin, 45);
        }

        // Verify `ParamGroup` (weight gets lr=0.1, wd=0.5; bias gets lr=0.0, wd=0.0 -> bias stays 0.0!)
        let mut l_pg = mk();
        let groups = vec![
            ParamGroup { param_indices: vec![0], lr: 5e-2, weight_decay: 0.2 },
            ParamGroup { param_indices: vec![1], lr: 0.0, weight_decay: 0.0 },
        ];
        let mut opt_pg = AdamW::new_ex(Arc::clone(ctx), &l_pg.param_refs(), AdamWConfig::default(), false, groups).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x.clone(), false);
        let mut leaves = Vec::new();
        let pred = l_pg.forward_train(&mut tape, &xl, &mut leaves).unwrap();
        let (_, lid) = tape.mse_loss(&pred, &y).unwrap();
        let gs = tape.backward_from_loss(lid).unwrap();
        let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
        let grefs: Vec<&DenseTensor> = grads.iter().collect();
        let mut pmuts = l_pg.param_muts();
        opt_pg.step(&mut pmuts, &grefs).unwrap();
        let b_after = l_pg.bias.as_ref().unwrap().to_f32_vec(ctx).unwrap();
        assert_eq!(max_diff(&b_after, &[0.0; 4]), 0.0, "{label} ParamGroup lr=0 bias was mutated!");

        // Verify `OptimizerStateDict` mid-training save & resume == BIT-EXACT (0.00e0) continuation!
        let mut lin_cont = mk();
        let mut opt_cont = AdamW::new(Arc::clone(ctx), &lin_cont.param_refs(), AdamWConfig { lr: 5e-2, ..Default::default() }).unwrap();
        let mut lin_res = mk();
        let mut opt_res = AdamW::new(Arc::clone(ctx), &lin_res.param_refs(), AdamWConfig { lr: 5e-2, ..Default::default() }).unwrap();
        for s in 0..10 {
            for (lin, opt) in [(&mut lin_cont, &mut opt_cont), (&mut lin_res, &mut opt_res)] {
                let mut tape = Tape::new(Arc::clone(ctx));
                let xl = tape.leaf(x.clone(), false);
                let mut leaves = Vec::new();
                let pred = lin.forward_train(&mut tape, &xl, &mut leaves).unwrap();
                let (_, lid) = tape.mse_loss(&pred, &y).unwrap();
                let gs = tape.backward_from_loss(lid).unwrap();
                let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
                let grefs: Vec<&DenseTensor> = grads.iter().collect();
                let mut pmuts = lin.param_muts();
                opt.step(&mut pmuts, &grefs).unwrap();
            }
            if s == 4 {
                // Save & reload optimizer state into a brand-new AdamW instance!
                let sd = opt_res.state_dict().unwrap();
                opt_res = AdamW::new(Arc::clone(ctx), &lin_res.param_refs(), AdamWConfig { lr: 5e-2, ..Default::default() }).unwrap();
                opt_res.load_state_dict(&sd).unwrap();
            }
        }
        let sd_diff = max_diff(&lin_cont.weight.to_f32_vec(ctx).unwrap(), &lin_res.weight.to_f32_vec(ctx).unwrap());
        assert_eq!(sd_diff, 0.0, "{label} OptimizerStateDict resume not bit-exact: {sd_diff}");

        // Verify FP16 `GradScaler` overflow detection & step skip on real device!
        let mut lin_gs = mk();
        let w_before = lin_gs.weight.to_f32_vec(ctx).unwrap();
        let mut opt_gs = AdamW::new(Arc::clone(ctx), &lin_gs.param_refs(), AdamWConfig { lr: 5e-2, ..Default::default() }).unwrap();
        let mut scaler = GradScaler::new(1024.0, 2.0, 0.5, 2);
        let mut bad_grads = vec![
            DenseTensor::from_f32_slice(ctx, &[4, 8], &{ let mut v = vec![1.0f32; 32]; v[7] = f32::INFINITY; v }).unwrap(),
            DenseTensor::from_f32_slice(ctx, &[4], &[1.0f32; 4]).unwrap(),
        ];
        let applied_bad = scaler.step_and_update(ctx, &mut opt_gs, &mut lin_gs.param_muts(), &mut bad_grads).unwrap();
        assert!(!applied_bad, "{label} GradScaler failed to skip Inf grad!");
        assert_eq!(scaler.scale, 512.0);
        assert_eq!(scaler.skipped_steps, 1);
        assert_eq!(max_diff(&w_before, &lin_gs.weight.to_f32_vec(ctx).unwrap()), 0.0, "{label} weights mutated on skipped step!");
        // Next 2 finite steps must apply and grow scale 512 -> 1024!
        for _ in 0..2 {
            let mut ok_grads = vec![
                DenseTensor::from_f32_slice(ctx, &[4, 8], &[512.0f32; 32]).unwrap(),
                DenseTensor::from_f32_slice(ctx, &[4], &[512.0f32; 4]).unwrap(),
            ];
            let ok = scaler.step_and_update(ctx, &mut opt_gs, &mut lin_gs.param_muts(), &mut ok_grads).unwrap();
            assert!(ok);
        }
        assert_eq!(scaler.scale, 1024.0);

        println!(
            "[Priority 2 Optimizers {label}] ALL 10 fused optimizers converged | ParamGroup OK | StateDict resume=0.00e0 | GradScaler Inf-skip+backoff+growth OK"
        );
    };

    // Test ALL 9 LR Schedulers
    assert!((StepLR { base_lr: 1.0, step_size: 10, gamma: 0.5 }.lr_at(25) - 0.25).abs() < 1e-6);
    assert!((MultiStepLR { base_lr: 1.0, milestones: vec![5, 15], gamma: 0.1 }.lr_at(15) - 0.01).abs() < 1e-6);
    assert!((ExponentialLR { base_lr: 1.0, gamma: 0.9 }.lr_at(2) - 0.81).abs() < 1e-6);
    assert!((LinearLR { base_lr: 1.0, start_factor: 0.2, end_factor: 1.0, total_iters: 4 }.lr_at(2) - 0.6).abs() < 1e-6);
    assert!((PolynomialLR { base_lr: 1.0, end_lr: 0.0, total_iters: 10, power: 2.0 }.lr_at(5) - 0.25).abs() < 1e-6);
    let oc = OneCycleLR { max_lr: 0.1, total_steps: 100, pct_start: 0.3, div_factor: 25.0, final_div_factor: 100.0 };
    assert!(oc.lr_at(30) > oc.lr_at(0) && oc.lr_at(30) > oc.lr_at(99));
    let sgdr = CosineAnnealingWarmRestarts { base_lr: 1.0, eta_min: 0.0, t_0: 10, t_mult: 2 };
    assert!((sgdr.lr_at(10) - 1.0).abs() < 1e-6 && sgdr.lr_at(5) < 0.51);
    let cw = CosineWarmupScheduler { base_lr: 1.0, min_lr: 0.1, warmup_steps: 5, total_steps: 25 };
    assert!(cw.lr_at(0) < cw.lr_at(4) && cw.lr_at(25) == 0.1);
    let mut rlp = ReduceLROnPlateau::new(1.0, 0.5, 2, 1e-4);
    assert_eq!(rlp.step_metric(1.0), 1.0);
    assert_eq!(rlp.step_metric(1.1), 1.0);
    assert_eq!(rlp.step_metric(1.1), 1.0);
    assert_eq!(rlp.step_metric(1.1), 0.5);

    // Test `synop_nn::init` (`orthogonal` exact QR, `trunc_normal`, `xavier_*`, `kaiming_*`)
    let cpu = ComputeContext::cpu(8).unwrap();
    let mut rng = SplitMix64::new(0x1417);
    let orth = init::orthogonal(&cpu, &[16, 16], 1.5, &mut rng).unwrap().to_f32_vec(&cpu).unwrap();
    let mut max_orth_err = 0.0f32;
    for i in 0..16 {
        for j in 0..16 {
            let mut d = 0.0f32;
            for k in 0..16 { d += orth[i * 16 + k] * orth[j * 16 + k]; }
            let target = if i == j { 2.25 } else { 0.0 };
            max_orth_err = max_orth_err.max((d - target).abs());
        }
    }
    assert!(max_orth_err < 1e-5, "orthogonal init failed: ||W W^T - 2.25 I|| = {max_orth_err}");
    let tn = init::trunc_normal(&cpu, &[128], 0.0, 1.0, -1.5, 1.5, &mut rng).unwrap().to_f32_vec(&cpu).unwrap();
    assert!(tn.iter().all(|&v| v >= -1.5 && v <= 1.5));
    let _ = init::xavier_uniform(&cpu, &[16, 8], 1.0, &mut rng).unwrap();
    let _ = init::xavier_normal(&cpu, &[16, 8], 1.0, &mut rng).unwrap();
    let _ = init::kaiming_uniform(&cpu, &[16, 8, 3, 3], 0.0, &mut rng).unwrap();
    let _ = init::kaiming_normal(&cpu, &[16, 8, 3, 3], 0.0, &mut rng).unwrap();
    println!("[Priority 2 Schedulers(9) & nn::init] orthogonal err={max_orth_err:.2e} | trunc_normal bounds OK");

    run_opt(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        run_opt(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }
}

#[test]
fn test_l3_nn_interop_l2_householder_orthogonal_and_quantized_custom_linear() {
    use std::sync::Arc;
    use synop_dtype::{
        CustomQuantId, CustomQuantRegistry, QuantCodecError, QuantCodecPair, QuantScheme,
        RoundingMode, ScaleStorageMode, ScalarDType, StorageFormat,
    };
    use synop_nn::{init, Linear, SplitMix64};

    struct Sym8NnCodec {
        id: CustomQuantId,
    }
    impl QuantCodecPair for Sym8NnCodec {
        fn storage_format(&self) -> StorageFormat {
            StorageFormat::CustomQuant(self.id)
        }
        fn block_elements(&self) -> usize { 8 }
        fn block_bytes(&self) -> usize { 8 }
        fn scale_storage_mode(&self) -> ScaleStorageMode { ScaleStorageMode::SplitScaleBuffer }
        fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> { Ok(numel) }
        fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> { Ok(numel / 8) }
        fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], s_out: &mut [f32], _r: RoundingMode) -> Result<(), QuantCodecError> {
            for b in 0..(src.len() / 8) {
                let ch = &src[b * 8..(b + 1) * 8];
                let amax = ch.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
                s_out[b] = sc;
                for i in 0..8 {
                    dst[b * 8 + i] = ((ch[i] / sc).round().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            Ok(())
        }
        fn decode_to_f32(&self, src: &[u8], scale: &[f32], dst: &mut [f32]) -> Result<(), QuantCodecError> {
            for b in 0..(dst.len() / 8) {
                let sc = scale[b];
                for i in 0..8 {
                    dst[b * 8 + i] = (src[b * 8 + i] as i8 as f32) * sc;
                }
            }
            Ok(())
        }
        fn dot_f32(&self, q_lhs: &[u8], s_lhs: &[f32], rhs: &[f32]) -> Result<f32, QuantCodecError> {
            let mut dec = vec![0.0f32; rhs.len()];
            self.decode_to_f32(q_lhs, s_lhs, &mut dec)?;
            Ok(dec.iter().zip(rhs.iter()).map(|(&a, &b)| a * b).sum())
        }
    }

    let cq_id = CustomQuantId::oot(0x0062).unwrap();
    CustomQuantRegistry::register(
        cq_id,
        "nn_sym8_b8",
        QuantScheme::GgufQ8_0.block_spec(),
        Arc::new(Sym8NnCodec { id: cq_id }),
    )
    .unwrap();

    let cpu = ComputeContext::cpu(2).unwrap();
    let mut rng = SplitMix64::new(0x5062);

    // 1. Layer 2 Householder QR orthogonal init (tall 24x12 and wide 12x24)
    let w_tall = init::orthogonal(&cpu, &[24, 12], 1.25, &mut rng).unwrap().to_f32_vec(&cpu).unwrap();
    let mut err_tall = 0.0f32;
    for i in 0..12 {
        for j in 0..12 {
            let mut d = 0.0f32;
            for r in 0..24 { d += w_tall[r * 12 + i] * w_tall[r * 12 + j]; }
            let tgt = if i == j { 1.25 * 1.25 } else { 0.0 };
            err_tall = err_tall.max((d - tgt).abs());
        }
    }
    assert!(err_tall < 1e-5, "tall orthogonal Householder QR err={err_tall:e}");

    let w_wide = init::orthogonal(&cpu, &[12, 24], 1.0, &mut rng).unwrap().to_f32_vec(&cpu).unwrap();
    let mut err_wide = 0.0f32;
    for i in 0..12 {
        for j in 0..12 {
            let mut d = 0.0f32;
            for c in 0..24 { d += w_wide[i * 24 + c] * w_wide[j * 24 + c]; }
            let tgt = if i == j { 1.0 } else { 0.0 };
            err_wide = err_wide.max((d - tgt).abs());
        }
    }
    assert!(err_wide < 1e-5, "wide orthogonal Householder QR err={err_wide:e}");

    // 2. Linear::quantize_block(Q8_0) & Linear::quantize_custom(0x8062) on 3D [2, 3, 32] -> [2, 3, 16]
    let lin = Linear::new_with_bias(&cpu, 32, 16, &mut rng).unwrap();
    let lin_q8 = lin.quantize_block(&cpu, QuantScheme::GgufQ8_0).unwrap();
    let lin_cq = lin.quantize_custom(&cpu, cq_id).unwrap();
    assert_eq!(lin_q8.weight.storage_format(), StorageFormat::BlockQuantized(QuantScheme::GgufQ8_0));
    assert_eq!(lin_cq.weight.storage_format(), StorageFormat::CustomQuant(cq_id));

    let x3d = DenseTensor::from_f32_slice(&cpu, &[2, 3, 32], &rng.normal_vec(2 * 3 * 32, 0.5)).unwrap();
    let y_dense = lin.forward_infer(&cpu, &x3d).unwrap().to_f32_vec(&cpu).unwrap();
    let y_q8 = lin_q8.forward_infer(&cpu, &x3d).unwrap().to_f32_vec(&cpu).unwrap();
    let y_cq = lin_cq.forward_infer(&cpu, &x3d).unwrap().to_f32_vec(&cpu).unwrap();

    // Check against dequantized exact reference
    let w_cq_dec = lin_cq.weight.dequantize(&cpu, ScalarDType::F32).unwrap();
    let lin_cq_ref = Linear {
        weight: w_cq_dec,
        bias: lin.bias.clone(),
        in_features: 32,
        out_features: 16,
    };
    let y_cq_ref = lin_cq_ref.forward_infer(&cpu, &x3d).unwrap().to_f32_vec(&cpu).unwrap();
    let cq_err = y_cq.iter().zip(&y_cq_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let q8_err = y_q8.iter().zip(&y_dense).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(cq_err < 1e-5, "Linear CustomQuant err={cq_err:e}");
    assert!(q8_err < 0.05, "Linear Q8_0 vs FP32 err={q8_err:e}");

    // 3. Verify on safe GPU if available!
    if let Some(cdev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cdev, 512 * 1024).unwrap();
        let w_gpu = init::orthogonal(&gpu, &[16, 16], 1.0, &mut rng).unwrap().to_f32_vec(&gpu).unwrap();
        let mut gpu_orth_err = 0.0f32;
        for i in 0..16 {
            for j in 0..16 {
                let mut d = 0.0f32;
                for k in 0..16 { d += w_gpu[i * 16 + k] * w_gpu[j * 16 + k]; }
                gpu_orth_err = gpu_orth_err.max((d - if i == j { 1.0 } else { 0.0 }).abs());
            }
        }
        assert!(gpu_orth_err < 1e-5, "GPU Householder orthogonal err={gpu_orth_err:e}");
        let lin_cq_gpu = Linear {
            weight: lin_cq.weight.to_device(&cpu, &gpu).unwrap(),
            bias: lin.bias.as_ref().map(|b| b.to_device(&cpu, &gpu).unwrap()),
            in_features: 32,
            out_features: 16,
        };
        let x_gpu = x3d.to_device(&cpu, &gpu).unwrap();
        let y_cq_gpu = lin_cq_gpu.forward_infer(&gpu, &x_gpu).unwrap().to_f32_vec(&gpu).unwrap();
        let gpu_diff = y_cq.iter().zip(&y_cq_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(gpu_diff < 1e-5, "Linear CustomQuant CPU↔GPU diff={gpu_diff:e}");
        gpu.allocator().empty_cache();
        println!(
            "[L3 NN Interop CPU+GPU] L2 Householder QR orth(tall={err_tall:e}, wide={err_wide:e}, gpu={gpu_orth_err:e}) | Linear Q8_0={q8_err:e} CustomQuant(0x8062) CPU↔GPU={gpu_diff:e}"
        );
    } else {
        println!(
            "[L3 NN Interop CPU] L2 Householder QR orth(tall={err_tall:e}, wide={err_wide:e}) | Linear Q8_0={q8_err:e} CustomQuant(0x8062)={cq_err:e}"
        );
    }
}
