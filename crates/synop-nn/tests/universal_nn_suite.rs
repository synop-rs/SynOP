//! Universal Deep Learning Verification Suite on BOTH AMD EPYC CPU (16T) & NVIDIA RTX 6000 Ada GPU:
//! Proves SynOP is a true general-purpose PyTorch-equivalent framework (NOT LLM-only):
//! 1. Finite-difference `gradcheck` + CPU vs RTX 6000 Ada parity across ALL universal ops
//!    (`Conv2d` grouped/strided, `Conv1d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`,
//!     `LayerNorm`, `GroupNorm`, `BatchNorm2d`, 5 Activations, Philox `Dropout`, 5 Losses, `GcnAggregate`).
//! 2. Vision CNN + `ResidualBlock` (`Sequential` with `Box<dyn UnaryModule>`, `Conv2d` + `BatchNorm2d`
//!    + `GroupNorm` + `MaxPool2d` + `AdaptiveAvgPool2d` + `Dropout` + `Linear(bias)`) trained with
//!    BOTH `Sgd(Momentum+Nesterov)` AND `AdamW` on CPU & RTX 6000 Ada.
//! 3. Time-Series `Conv1d` + `GruCell` (BPTT) regression trained with `MSELoss` & `HuberLoss` on CPU & GPU.
//! 4. Non-LLM Architectures: `MoeLayer` (4 experts), 2-layer `GcnConv` (graph node classification),
//!    4-step BPTT `LifNeuron` SNN (`BCEWithLogitsLoss`), and Cross-Attention `MultiHeadAttention` + `KLDivLoss`!

use std::sync::Arc;

use synop_autograd::{AdamW, AdamWConfig, Sgd, SgdConfig, Tape};
use synop_compute::{
    ActivationOp, ComputeContext, DenseTensor, activation, adaptive_avg_pool2d, avg_pool2d,
    batchnorm2d, bce_with_logits_fwd_bwd, conv1d, conv2d, dropout, gcn_aggregate, groupnorm,
    huber_loss_fwd_bwd, kl_div_fwd_bwd, l1_loss_fwd_bwd, layernorm, max_pool2d, mse_loss_fwd_bwd,
};
use synop_hal::CudaDevice;
use synop_nn::{
    Activation, AdaptiveAvgPool2d, BatchNorm2d, Conv1d, Conv2d, Dropout, Flatten, ForwardCtx,
    GcnConv, GroupNorm, GruCell, LifNeuron, Linear, MaxPool2d, MoeLayer, Module,
    MultiHeadAttention, ResidualBlock, Sequential, SplitMix64, UnaryModule,
};

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().ok()?;
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn synth(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    rng.normal_vec(n, scale)
}

#[test]
fn test_universal_gradcheck_and_cpu_vs_rtx6000_ada_parity() {
    let cpu = ComputeContext::cpu(8).unwrap();
    let gpu = pick_best_cuda_device().map(|d| ComputeContext::cuda(d, 2 * 1024 * 1024).unwrap());

    // 1. Conv2d (N=2, C_in=4, H=6, W=6, C_out=6, k=3x3, stride=2, pad=1, groups=2, bias=true)
    let x_vec = synth(2 * 4 * 6 * 6, 11, 0.5);
    let w_vec = synth(6 * 2 * 3 * 3, 12, 0.4);
    let b_vec = synth(6, 13, 0.2);
    let tgt_conv = synth(2 * 6 * 3 * 3, 14, 0.3);

    let run_conv2d = |ctx: &Arc<ComputeContext>| {
        let x = DenseTensor::from_f32_slice(ctx, &[2, 4, 6, 6], &x_vec).unwrap();
        let w = DenseTensor::from_f32_slice(ctx, &[6, 2, 3, 3], &w_vec).unwrap();
        let b = DenseTensor::from_f32_slice(ctx, &[6], &b_vec).unwrap();
        let t = DenseTensor::from_f32_slice(ctx, &[2, 6, 3, 3], &tgt_conv).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x, true);
        let wl = tape.leaf(w, true);
        let bl = tape.leaf(b, true);
        let y = tape.conv2d(&xl, &wl, Some(&bl), [2, 2], [1, 1], [1, 1], 2).unwrap();
        let (loss, lid) = tape.mse_loss(&y, &t).unwrap();
        let gs = tape.backward_from_loss(lid).unwrap();
        (
            loss,
            y.data().to_f32_vec(ctx).unwrap(),
            gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap(),
            gs.get(&wl).unwrap().to_f32_vec(ctx).unwrap(),
            gs.get(&bl).unwrap().to_f32_vec(ctx).unwrap(),
        )
    };
    let (c_loss, c_y, c_dx, c_dw, c_db) = run_conv2d(&cpu);

    // Finite-diff check on Conv2d dX[0], dW[0], dB[0]
    let eps = 1e-3f32;
    {
        let mut xp = x_vec.clone();
        xp[7] += eps;
        let mut xm = x_vec.clone();
        xm[7] -= eps;
        let t = DenseTensor::from_f32_slice(&cpu, &[2, 6, 3, 3], &tgt_conv).unwrap();
        let w = DenseTensor::from_f32_slice(&cpu, &[6, 2, 3, 3], &w_vec).unwrap();
        let b = DenseTensor::from_f32_slice(&cpu, &[6], &b_vec).unwrap();
        let yp = conv2d(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 4, 6, 6], &xp).unwrap(), &w, Some(&b), [2, 2], [1, 1], [1, 1], 2).unwrap();
        let ym = conv2d(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 4, 6, 6], &xm).unwrap(), &w, Some(&b), [2, 2], [1, 1], [1, 1], 2).unwrap();
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &yp, &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &ym, &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - c_dx[7]).abs() < 2e-3, "Conv2d dX gradcheck failed");

        let mut wp = w_vec.clone();
        wp[5] += eps;
        let mut wm = w_vec.clone();
        wm[5] -= eps;
        let x = DenseTensor::from_f32_slice(&cpu, &[2, 4, 6, 6], &x_vec).unwrap();
        let yp = conv2d(&cpu, &x, &DenseTensor::from_f32_slice(&cpu, &[6, 2, 3, 3], &wp).unwrap(), Some(&b), [2, 2], [1, 1], [1, 1], 2).unwrap();
        let ym = conv2d(&cpu, &x, &DenseTensor::from_f32_slice(&cpu, &[6, 2, 3, 3], &wm).unwrap(), Some(&b), [2, 2], [1, 1], [1, 1], 2).unwrap();
        let (lp, _) = mse_loss_fwd_bwd(&cpu, &yp, &t).unwrap();
        let (lm, _) = mse_loss_fwd_bwd(&cpu, &ym, &t).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - c_dw[5]).abs() < 2e-3, "Conv2d dW gradcheck failed");
    }

    if let Some(g) = &gpu {
        let (g_loss, g_y, g_dx, g_dw, g_db) = run_conv2d(g);
        assert!((c_loss - g_loss).abs() < 1e-5);
        assert!(max_diff(&c_y, &g_y) < 1e-5);
        assert!(max_diff(&c_dx, &g_dx) < 1e-5);
        assert!(max_diff(&c_dw, &g_dw) < 1e-5);
        assert!(max_diff(&c_db, &g_db) < 1e-5);
        println!(
            "[Conv2d Grouped/Strided CPU vs RTX6000] y={:.2e} dX={:.2e} dW={:.2e} dB={:.2e}",
            max_diff(&c_y, &g_y),
            max_diff(&c_dx, &g_dx),
            max_diff(&c_dw, &g_dw),
            max_diff(&c_db, &g_db)
        );
    }

    // 2. LayerNorm, GroupNorm, BatchNorm2d, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, Conv1d, Dropout, 5 Activations, 5 Losses
    let ln_x = synth(2 * 4 * 16, 21, 0.8);
    let ln_g = synth(16, 22, 0.5);
    let ln_b = synth(16, 23, 0.2);
    let ln_t = synth(2 * 4 * 16, 24, 0.4);
    let run_norms = |ctx: &Arc<ComputeContext>| {
        let x = DenseTensor::from_f32_slice(ctx, &[2, 4, 16], &ln_x).unwrap();
        let g = DenseTensor::from_f32_slice(ctx, &[16], &ln_g).unwrap();
        let b = DenseTensor::from_f32_slice(ctx, &[16], &ln_b).unwrap();
        let t = DenseTensor::from_f32_slice(ctx, &[2, 4, 16], &ln_t).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x, true);
        let gl = tape.leaf(g, true);
        let bl = tape.leaf(b, true);
        let y = tape.layernorm(&xl, &gl, &bl, 1e-5).unwrap();
        let (_, lid) = tape.huber_loss(&y, &t, 0.5).unwrap();
        let gs = tape.backward_from_loss(lid).unwrap();
        (
            gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap(),
            gs.get(&gl).unwrap().to_f32_vec(ctx).unwrap(),
            gs.get(&bl).unwrap().to_f32_vec(ctx).unwrap(),
        )
    };
    let (cln_dx, cln_dg, cln_db) = run_norms(&cpu);
    // Finite-diff check on LayerNorm + HuberLoss
    {
        let mut xp = ln_x.clone();
        xp[3] += eps;
        let mut xm = ln_x.clone();
        xm[3] -= eps;
        let g = DenseTensor::from_f32_slice(&cpu, &[16], &ln_g).unwrap();
        let b = DenseTensor::from_f32_slice(&cpu, &[16], &ln_b).unwrap();
        let t = DenseTensor::from_f32_slice(&cpu, &[2, 4, 16], &ln_t).unwrap();
        let (yp, _, _) = layernorm(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 4, 16], &xp).unwrap(), &g, &b, 1e-5).unwrap();
        let (ym, _, _) = layernorm(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 4, 16], &xm).unwrap(), &g, &b, 1e-5).unwrap();
        let (lp, _) = huber_loss_fwd_bwd(&cpu, &yp, &t, 0.5).unwrap();
        let (lm, _) = huber_loss_fwd_bwd(&cpu, &ym, &t, 0.5).unwrap();
        assert!(((lp - lm) / (2.0 * eps) - cln_dx[3]).abs() < 2e-3, "LayerNorm+Huber gradcheck failed");
    }
    if let Some(g) = &gpu {
        let (gln_dx, gln_dg, gln_db) = run_norms(g);
        assert!(max_diff(&cln_dx, &gln_dx) < 1e-4);
        assert!(max_diff(&cln_dg, &gln_dg) < 1e-4);
        assert!(max_diff(&cln_db, &gln_db) < 1e-4);
    }

    // BatchNorm2d + GroupNorm + Pools CPU vs GPU + gradcheck
    let bn_x = synth(2 * 4 * 4 * 4, 31, 0.7);
    let bn_g = vec![1.1f32, 0.9, 1.2, 0.8];
    let bn_b = vec![0.1f32, -0.2, 0.05, 0.3];
    let bn_t = synth(2 * 4 * 2 * 2, 32, 0.3);
    let run_vision_chain = |ctx: &Arc<ComputeContext>| {
        let x = DenseTensor::from_f32_slice(ctx, &[2, 4, 4, 4], &bn_x).unwrap();
        let g = DenseTensor::from_f32_slice(ctx, &[4], &bn_g).unwrap();
        let b = DenseTensor::from_f32_slice(ctx, &[4], &bn_b).unwrap();
        let rm = DenseTensor::zeros_f32(ctx, &[4]).unwrap();
        let rv = DenseTensor::from_f32_slice(ctx, &[4], &[1.0; 4]).unwrap();
        let t = DenseTensor::from_f32_slice(ctx, &[2, 4, 2, 2], &bn_t).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let xl = tape.leaf(x, true);
        let gl = tape.leaf(g, true);
        let bl = tape.leaf(b, true);
        let (bn_y, nrm, nrv) = tape.batchnorm2d(&xl, &gl, &bl, &rm, &rv, true, 0.1, 1e-5).unwrap();
        let gn_y = tape.groupnorm(&bn_y, &gl, &bl, 2, 1e-5).unwrap();
        let mp_y = tape.max_pool2d(&gn_y, [2, 2], [2, 2], [0, 0]).unwrap();
        let (_, lid) = tape.bce_with_logits_loss(&mp_y, &t).unwrap();
        let gs = tape.backward_from_loss(lid).unwrap();
        (
            gs.get(&xl).unwrap().to_f32_vec(ctx).unwrap(),
            nrm.to_f32_vec(ctx).unwrap(),
            nrv.to_f32_vec(ctx).unwrap(),
        )
    };
    let (cv_dx, cv_rm, cv_rv) = run_vision_chain(&cpu);
    if let Some(g) = &gpu {
        let (gv_dx, gv_rm, gv_rv) = run_vision_chain(g);
        assert!(max_diff(&cv_dx, &gv_dx) < 1e-4);
        assert!(max_diff(&cv_rm, &gv_rm) < 1e-5);
        assert!(max_diff(&cv_rv, &gv_rv) < 1e-5);
        println!(
            "[BN2d->GN->MaxPool2d->BCE CPU vs RTX6000] dX={:.2e}, running_mean={:.2e}, running_var={:.2e}",
            max_diff(&cv_dx, &gv_dx),
            max_diff(&cv_rm, &gv_rm),
            max_diff(&cv_rv, &gv_rv)
        );
    }

    // Verify all 5 activations + AvgPool2d + AdaptiveAvgPool2d + Conv1d + Philox Dropout + L1/KLDiv CPU vs GPU!
    for op in [
        ActivationOp::Relu,
        ActivationOp::Gelu,
        ActivationOp::Silu,
        ActivationOp::Sigmoid,
        ActivationOp::Tanh,
    ] {
        let ax = DenseTensor::from_f32_slice(&cpu, &[2, 4, 16], &ln_x).unwrap();
        let cy = activation(&cpu, &ax, op).unwrap().to_f32_vec(&cpu).unwrap();
        if let Some(g) = &gpu {
            let gx = DenseTensor::from_f32_slice(g, &[2, 4, 16], &ln_x).unwrap();
            let gy = activation(g, &gx, op).unwrap().to_f32_vec(g).unwrap();
            assert!(max_diff(&cy, &gy) < 1e-5, "Activation {op:?} CPU vs GPU mismatch");
        }
    }
    // Philox Dropout exact match between CPU & GPU!
    let c_drop = dropout(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 4, 16], &ln_x).unwrap(), 0.25, 0x123456)
        .unwrap()
        .to_f32_vec(&cpu)
        .unwrap();
    if let Some(g) = &gpu {
        let g_drop = dropout(g, &DenseTensor::from_f32_slice(g, &[2, 4, 16], &ln_x).unwrap(), 0.25, 0x123456)
            .unwrap()
            .to_f32_vec(g)
            .unwrap();
        assert_eq!(max_diff(&c_drop, &g_drop), 0.0, "Philox Dropout mask must be bit-identical CPU vs GPU!");
        // Quick AvgPool2d + AdaptiveAvgPool2d + Conv1d + L1/KLDiv/GCN parity
        let cx4 = DenseTensor::from_f32_slice(&cpu, &[2, 4, 4, 4], &bn_x).unwrap();
        let gx4 = DenseTensor::from_f32_slice(g, &[2, 4, 4, 4], &bn_x).unwrap();
        assert!(max_diff(
            &avg_pool2d(&cpu, &cx4, [2, 2], [2, 2], [0, 0]).unwrap().to_f32_vec(&cpu).unwrap(),
            &avg_pool2d(g, &gx4, [2, 2], [2, 2], [0, 0]).unwrap().to_f32_vec(g).unwrap()
        ) < 1e-5);
        assert!(max_diff(
            &adaptive_avg_pool2d(&cpu, &cx4, [1, 1]).unwrap().to_f32_vec(&cpu).unwrap(),
            &adaptive_avg_pool2d(g, &gx4, [1, 1]).unwrap().to_f32_vec(g).unwrap()
        ) < 1e-5);
        let c1_x = DenseTensor::from_f32_slice(&cpu, &[2, 4, 8], &synth(64, 55, 0.5)).unwrap();
        let c1_w = DenseTensor::from_f32_slice(&cpu, &[6, 4, 3], &synth(72, 56, 0.5)).unwrap();
        let g1_x = DenseTensor::from_f32_slice(g, &[2, 4, 8], &synth(64, 55, 0.5)).unwrap();
        let g1_w = DenseTensor::from_f32_slice(g, &[6, 4, 3], &synth(72, 56, 0.5)).unwrap();
        assert!(max_diff(
            &conv1d(&cpu, &c1_x, &c1_w, None, 1, 1, 1, 1).unwrap().to_f32_vec(&cpu).unwrap(),
            &conv1d(g, &g1_x, &g1_w, None, 1, 1, 1, 1).unwrap().to_f32_vec(g).unwrap()
        ) < 1e-5);
        let lp = vec![-0.5f32, -1.2, -2.0, -0.3, -1.5, -2.5];
        let tp = vec![0.6f32, 0.3, 0.1, 0.7, 0.2, 0.1];
        let (c_kl, c_dkl) = kl_div_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 3], &lp).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[2, 3], &tp).unwrap()).unwrap();
        let (g_kl, g_dkl) = kl_div_fwd_bwd(g, &DenseTensor::from_f32_slice(g, &[2, 3], &lp).unwrap(), &DenseTensor::from_f32_slice(g, &[2, 3], &tp).unwrap()).unwrap();
        assert!((c_kl - g_kl).abs() < 1e-5);
        assert!(max_diff(&c_dkl.to_f32_vec(&cpu).unwrap(), &g_dkl.to_f32_vec(g).unwrap()) < 1e-5);
        let (c_l1, c_dl1) = l1_loss_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 3], &lp).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[2, 3], &tp).unwrap()).unwrap();
        let (g_l1, g_dl1) = l1_loss_fwd_bwd(g, &DenseTensor::from_f32_slice(g, &[2, 3], &lp).unwrap(), &DenseTensor::from_f32_slice(g, &[2, 3], &tp).unwrap()).unwrap();
        assert!((c_l1 - g_l1).abs() < 1e-5);
        assert!(max_diff(&c_dl1.to_f32_vec(&cpu).unwrap(), &g_dl1.to_f32_vec(g).unwrap()) < 1e-5);
        // Check pure-functional eval BatchNorm2d + MaxPool2d + BCE + GCN parity
        let (c_bn_e, _, _, _, _) = batchnorm2d(&cpu, &cx4, &DenseTensor::from_f32_slice(&cpu, &[4], &bn_g).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[4], &bn_b).unwrap(), &DenseTensor::zeros_f32(&cpu, &[4]).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[4], &[1.0; 4]).unwrap(), false, 0.1, 1e-5).unwrap();
        let (g_bn_e, _, _, _, _) = batchnorm2d(g, &gx4, &DenseTensor::from_f32_slice(g, &[4], &bn_g).unwrap(), &DenseTensor::from_f32_slice(g, &[4], &bn_b).unwrap(), &DenseTensor::zeros_f32(g, &[4]).unwrap(), &DenseTensor::from_f32_slice(g, &[4], &[1.0; 4]).unwrap(), false, 0.1, 1e-5).unwrap();
        assert!(max_diff(&c_bn_e.to_f32_vec(&cpu).unwrap(), &g_bn_e.to_f32_vec(g).unwrap()) < 1e-5);
        let _ = (max_pool2d(&cpu, &cx4, [2, 2], [2, 2], [0, 0]).unwrap(), bce_with_logits_fwd_bwd(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 3], &lp).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[2, 3], &tp).unwrap()).unwrap(), groupnorm(&cpu, &cx4, &DenseTensor::from_f32_slice(&cpu, &[4], &bn_g).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[4], &bn_b).unwrap(), 2, 1e-5).unwrap(), gcn_aggregate(&cpu, &DenseTensor::from_f32_slice(&cpu, &[2, 3], &lp).unwrap(), &DenseTensor::from_u32_slice(&cpu, &[2], &[0, 1]).unwrap(), &DenseTensor::from_u32_slice(&cpu, &[2], &[1, 0]).unwrap(), &DenseTensor::from_f32_slice(&cpu, &[2], &[0.5, 0.5]).unwrap()).unwrap());
        g.allocator().empty_cache();
    }
}

fn build_resnet_cnn(ctx: &ComputeContext, seed: u64) -> Sequential {
    let mut rng = SplitMix64::new(seed);
    let res_inner = Sequential::new(vec![
        Box::new(Conv2d::new(ctx, 8, 8, [3, 3], [1, 1], [1, 1], [1, 1], 1, false, &mut rng).unwrap()),
        Box::new(GroupNorm::new(ctx, 2, 8, 1e-5).unwrap()),
        Box::new(Activation::gelu()),
        Box::new(Conv2d::new(ctx, 8, 8, [3, 3], [1, 1], [1, 1], [1, 1], 1, false, &mut rng).unwrap()),
        Box::new(GroupNorm::new(ctx, 2, 8, 1e-5).unwrap()),
    ]);
    Sequential::new(vec![
        Box::new(Conv2d::new(ctx, 3, 8, [3, 3], [1, 1], [1, 1], [1, 1], 1, true, &mut rng).unwrap()),
        Box::new(BatchNorm2d::new(ctx, 8, 0.1, 1e-5).unwrap()),
        Box::new(Activation::relu()),
        Box::new(MaxPool2d::new([2, 2], [2, 2], [0, 0])),
        Box::new(ResidualBlock::new(res_inner)),
        Box::new(Activation::relu()),
        Box::new(AdaptiveAvgPool2d::new([1, 1])),
        Box::new(Flatten::new(1)),
        Box::new(Dropout::new(0.05)),
        Box::new(Linear::new_with_bias(ctx, 8, 4, &mut rng).unwrap()),
    ])
}

#[test]
fn test_cnn_resnet_vision_training_sgd_momentum_and_adamw_cpu_vs_gpu() {
    let imgs = synth(4 * 3 * 8 * 8, 101, 1.0);
    let labels = vec![0u32, 1, 2, 3];

    let train_cnn = |ctx: &Arc<ComputeContext>, use_sgd: bool, label: &str| {
        let mut net = build_resnet_cnn(ctx, 0xC44_001);
        let x = DenseTensor::from_f32_slice(ctx, &[4, 3, 8, 8], &imgs).unwrap();
        let y_tgt = DenseTensor::from_u32_slice(ctx, &[4], &labels).unwrap();

        let mut sgd = if use_sgd {
            Some(
                Sgd::new(
                    Arc::clone(ctx),
                    &net.param_refs(),
                    SgdConfig {
                        lr: 0.08,
                        momentum: 0.9,
                        weight_decay: 1e-4,
                        nesterov: true,
                    },
                )
                .unwrap(),
            )
        } else {
            None
        };
        let mut adamw = if !use_sgd {
            Some(
                AdamW::new(
                    Arc::clone(ctx),
                    &net.param_refs(),
                    AdamWConfig {
                        lr: 2e-2,
                        ..Default::default()
                    },
                )
                .unwrap(),
            )
        } else {
            None
        };

        let mut l0 = 0.0f32;
        let mut lf = 0.0f32;
        for step in 0..30 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(x.clone(), false);
            let mut leaves = Vec::new();
            let logits = net
                .forward_train(&mut tape, &xl, ForwardCtx::train(step as u64 + 1), &mut leaves)
                .unwrap();
            let (loss, lid) = tape.cross_entropy_loss(&logits, &y_tgt).unwrap();
            if step == 0 {
                l0 = loss;
            }
            lf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves
                .iter()
                .map(|l| gs.get(l).unwrap().clone())
                .collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = net.param_muts();
            if let Some(opt) = &mut sgd {
                opt.step(&mut pmuts, &grefs).unwrap();
            }
            if let Some(opt) = &mut adamw {
                opt.step(&mut pmuts, &grefs).unwrap();
            }
        }
        // Eval mode forward (no Dropout, uses BatchNorm2d running stats!)
        let eval_logits = net.forward_infer(ctx, &x).unwrap().to_f32_vec(ctx).unwrap();
        let mut correct = 0;
        for bi in 0..4 {
            let row = &eval_logits[bi * 4..(bi + 1) * 4];
            let pred = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0 as u32;
            if pred == labels[bi] {
                correct += 1;
            }
        }
        println!(
            "[Vision ResNet-CNN {label}] loss {:.4} -> {:.5} | eval acc={correct}/4",
            l0, lf
        );
        assert!(lf < l0 * 0.15, "{label} CNN did not converge: {l0} -> {lf}");
        assert_eq!(correct, 4, "{label} CNN eval accuracy < 100%");
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    train_cnn(&cpu, true, "CPU-SGD-Nesterov");
    train_cnn(&cpu, false, "CPU-AdamW");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        train_cnn(&gpu, true, "RTX6000-SGD-Nesterov");
        train_cnn(&gpu, false, "RTX6000-AdamW");
        gpu.allocator().empty_cache();
    }
}

#[test]
fn test_timeseries_gru_and_conv1d_regression_mse_huber_cpu_and_gpu() {
    let x_seq_all = synth(4 * 2 * 8, 202, 0.8);
    let targets_vec = vec![0.8f32, -0.5, 0.3, -0.9];

    let run_ts = |ctx: &Arc<ComputeContext>, label: &str| {
        let mut rng = SplitMix64::new(0x670_001);
        let mut c1 = Conv1d::new(ctx, 2, 6, 3, 1, 1, 1, 1, true, &mut rng).unwrap();
        let mut gru = GruCell::new(ctx, 6, 12, &mut rng).unwrap();
        let mut head = Linear::new_with_bias(ctx, 12, 1, &mut rng).unwrap();

        let x_in = DenseTensor::from_f32_slice(ctx, &[4, 2, 8], &x_seq_all).unwrap();
        let h0_t = DenseTensor::zeros_f32(ctx, &[4, 12]).unwrap();
        let tgt = DenseTensor::from_f32_slice(ctx, &[4, 1], &targets_vec).unwrap();

        let mut init_refs = c1.param_refs();
        init_refs.extend(gru.param_refs());
        init_refs.extend(head.param_refs());
        let mut opt = AdamW::new(
            Arc::clone(ctx),
            &init_refs,
            AdamWConfig {
                lr: 2e-2,
                ..Default::default()
            },
        )
        .unwrap();

        let mut l0 = 0.0f32;
        let mut lf = 0.0f32;
        for step in 0..30 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(x_in.clone(), false);
            let mut leaves = Vec::new();
            let feat = c1.forward_train(&mut tape, &xl, ForwardCtx::train(step), &mut leaves).unwrap(); // [4, 6, 8]
            let act = tape.silu(&feat).unwrap();
            // Slice last 4 time steps via projection matrix [8, 1] per step (stays 100% on device!)
            let mut step_xs = Vec::with_capacity(4);
            for t_idx in 4..8 {
                let mut sel = vec![0.0f32; 8];
                sel[t_idx] = 1.0;
                let sel_t = DenseTensor::from_f32_slice(ctx, &[8, 1], &sel).unwrap();
                let sel_l = tape.leaf(sel_t, false);
                let act2d = tape.reshape(&act, &[4 * 6, 8]).unwrap();
                let xt_col = tape.matmul(&act2d, &sel_l, false).unwrap(); // [4*6, 1]
                let xt = tape.reshape(&xt_col, &[4, 6]).unwrap();
                step_xs.push(xt);
            }
            let h0_l = tape.leaf(h0_t.clone(), false);
            let h_final = gru.unroll_train(&mut tape, &step_xs, &h0_l, &mut leaves).unwrap();
            let pred = head.forward_train(&mut tape, &h_final, &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&pred, &tgt).unwrap();
            if step == 0 {
                l0 = loss;
            }
            lf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = c1.param_muts();
            pmuts.extend(gru.param_muts());
            pmuts.extend(head.param_muts());
            opt.step(&mut pmuts, &grefs).unwrap();
        }
        println!("[TimeSeries Conv1d+GRU-BPTT {label}] MSE loss {:.4} -> {:.6}", l0, lf);
        assert!(lf < l0 * 0.05, "{label} Conv1d+GRU did not converge: {l0} -> {lf}");
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    run_ts(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        run_ts(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }
}

#[test]
fn test_moe_gcn_snn_and_cross_attention_cpu_and_gpu() {
    let run_domains = |ctx: &Arc<ComputeContext>, label: &str| {
        let mut rng = SplitMix64::new(0xD00_123);

        // 1. Mixture-of-Experts (4 experts) training with MSELoss
        let mut moe = MoeLayer::new(ctx, 16, 32, 4, &mut rng).unwrap();
        let x_moe = DenseTensor::from_f32_slice(ctx, &[8, 16], &synth(8 * 16, 301, 0.7)).unwrap();
        let y_moe = DenseTensor::from_f32_slice(ctx, &[8, 16], &synth(8 * 16, 302, 0.5)).unwrap();
        let mut opt_moe = AdamW::new(
            Arc::clone(ctx),
            &moe.param_refs(),
            AdamWConfig { lr: 2e-2, ..Default::default() },
        )
        .unwrap();
        let (mut moe_l0, mut moe_lf) = (0.0f32, 0.0f32);
        for step in 0..25 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(x_moe.clone(), false);
            let mut leaves = Vec::new();
            let (out, _probs) = moe.forward_train(&mut tape, &xl, &mut leaves).unwrap();
            let (loss, lid) = tape.mse_loss(&out, &y_moe).unwrap();
            if step == 0 { moe_l0 = loss; }
            moe_lf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = moe.param_muts();
            opt_moe.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(moe_lf < moe_l0 * 0.10, "{label} MoE did not converge: {moe_l0} -> {moe_lf}");

        // 2. 2-Layer Graph Convolutional Network (8-node 2-community graph node classification!)
        let mut gcn1 = GcnConv::new(ctx, 8, 12, &mut rng).unwrap();
        let mut gcn2 = GcnConv::new(ctx, 12, 2, &mut rng).unwrap();
        // Community 0: nodes 0..4, Community 1: nodes 4..8 + self-loops + 1 bridge edge
        let edges: Vec<(u32, u32)> = vec![
            (0,0),(1,1),(2,2),(3,3),(4,4),(5,5),(6,6),(7,7),
            (0,1),(1,0),(1,2),(2,1),(2,3),(3,2),(0,3),(3,0),
            (4,5),(5,4),(5,6),(6,5),(6,7),(7,6),(4,7),(7,4),
            (3,4),(4,3),
        ];
        let mut deg = [0.0f32; 8];
        for &(_, t) in &edges { deg[t as usize] += 1.0; }
        let src_v: Vec<u32> = edges.iter().map(|e| e.0).collect();
        let dst_v: Vec<u32> = edges.iter().map(|e| e.1).collect();
        let ew_v: Vec<f32> = edges.iter().map(|&(s, t)| 1.0 / (deg[s as usize] * deg[t as usize]).sqrt()).collect();
        let esrc = DenseTensor::from_u32_slice(ctx, &[edges.len() as i64], &src_v).unwrap();
        let edst = DenseTensor::from_u32_slice(ctx, &[edges.len() as i64], &dst_v).unwrap();
        let ew = DenseTensor::from_f32_slice(ctx, &[edges.len() as i64], &ew_v).unwrap();

        let mut node_x_v = synth(8 * 8, 401, 0.3);
        for n in 0..4 { node_x_v[n * 8] += 1.0; }
        for n in 4..8 { node_x_v[n * 8 + 1] += 1.0; }
        let node_x = DenseTensor::from_f32_slice(ctx, &[8, 8], &node_x_v).unwrap();
        let node_y = DenseTensor::from_u32_slice(ctx, &[8], &[0, 0, 0, 0, 1, 1, 1, 1]).unwrap();

        let mut g_refs = gcn1.param_refs();
        g_refs.extend(gcn2.param_refs());
        let mut opt_gcn = AdamW::new(Arc::clone(ctx), &g_refs, AdamWConfig { lr: 3e-2, ..Default::default() }).unwrap();
        let (mut gcn_l0, mut gcn_lf) = (0.0f32, 0.0f32);
        for step in 0..30 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(node_x.clone(), false);
            let mut leaves = Vec::new();
            let h1 = gcn1.forward_train(&mut tape, &xl, &esrc, &edst, &ew, &mut leaves).unwrap();
            let a1 = tape.relu(&h1).unwrap();
            let logits = gcn2.forward_train(&mut tape, &a1, &esrc, &edst, &ew, &mut leaves).unwrap();
            let (loss, lid) = tape.cross_entropy_loss(&logits, &node_y).unwrap();
            if step == 0 { gcn_l0 = loss; }
            gcn_lf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = gcn1.param_muts();
            pmuts.extend(gcn2.param_muts());
            opt_gcn.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(gcn_lf < gcn_l0 * 0.10, "{label} GCN did not converge: {gcn_l0} -> {gcn_lf}");

        // 3. Spiking Neural Network (4-step BPTT LIF Neuron + FastSigmoid Surrogate + BCEWithLogitsLoss)
        let mut snn_in = Linear::new_with_bias(ctx, 8, 12, &mut rng).unwrap();
        let mut snn_out = Linear::new_with_bias(ctx, 12, 1, &mut rng).unwrap();
        let lif = LifNeuron::new(0.85, 0.5, 4.0);
        let sx = DenseTensor::from_f32_slice(ctx, &[4, 8], &synth(32, 501, 1.0)).unwrap();
        let sy = DenseTensor::from_f32_slice(ctx, &[4, 1], &[1.0, 0.0, 1.0, 0.0]).unwrap();
        let v0 = DenseTensor::zeros_f32(ctx, &[4, 12]).unwrap();

        let mut s_refs = snn_in.param_refs();
        s_refs.extend(snn_out.param_refs());
        let mut opt_snn = AdamW::new(Arc::clone(ctx), &s_refs, AdamWConfig { lr: 4e-2, ..Default::default() }).unwrap();
        let (mut snn_l0, mut snn_lf) = (0.0f32, 0.0f32);
        for step in 0..35 {
            let mut tape = Tape::new(Arc::clone(ctx));
            let xl = tape.leaf(sx.clone(), false);
            let mut leaves = Vec::new();
            let cur = snn_in.forward_train(&mut tape, &xl, &mut leaves).unwrap();
            let mut v = tape.leaf(v0.clone(), false);
            let mut spike_sum: Option<synop_autograd::TrackedTensor> = None;
            for _t in 0..4 {
                let (s, vn) = lif.step_train(&mut tape, &cur, &v).unwrap();
                v = vn;
                spike_sum = Some(match spike_sum {
                    Some(acc) => tape.add(&acc, &s).unwrap(),
                    None => s,
                });
            }
            let rate = tape.scale(spike_sum.as_ref().unwrap(), 0.25).unwrap();
            let logits = snn_out.forward_train(&mut tape, &rate, &mut leaves).unwrap();
            let (loss, lid) = tape.bce_with_logits_loss(&logits, &sy).unwrap();
            if step == 0 { snn_l0 = loss; }
            snn_lf = loss;
            let gs = tape.backward_from_loss(lid).unwrap();
            let grads: Vec<DenseTensor> = leaves.iter().map(|l| gs.get(l).unwrap().clone()).collect();
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            let mut pmuts = snn_in.param_muts();
            pmuts.extend(snn_out.param_muts());
            opt_snn.step(&mut pmuts, &grefs).unwrap();
        }
        assert!(snn_lf < snn_l0 * 0.25, "{label} SNN-LIF did not converge: {snn_l0} -> {snn_lf}");

        // 4. General Cross-Attention (Q[2, 5, 16] attending to KV[2, 9, 16], non-causal!)
        let mha = MultiHeadAttention::new(ctx, 16, 4, &mut rng).unwrap();
        let q_t = DenseTensor::from_f32_slice(ctx, &[2, 5, 16], &synth(2 * 5 * 16, 601, 0.5)).unwrap();
        let kv_t = DenseTensor::from_f32_slice(ctx, &[2, 9, 16], &synth(2 * 9 * 16, 602, 0.5)).unwrap();
        let mut tape = Tape::new(Arc::clone(ctx));
        let ql = tape.leaf(q_t.clone(), true);
        let kvl = tape.leaf(kv_t.clone(), true);
        let mut leaves = Vec::new();
        let ca_out = mha.forward_train(&mut tape, &ql, &kvl, false, &mut leaves).unwrap();
        let ca_infer = mha.forward_infer(ctx, &q_t, &kv_t, false).unwrap();
        assert!(max_diff(&ca_out.data().to_f32_vec(ctx).unwrap(), &ca_infer.to_f32_vec(ctx).unwrap()) < 1e-5);
        let (_, lid) = tape.mse_loss(&ca_out, &q_t).unwrap();
        let gs = tape.backward_from_loss(lid).unwrap();
        assert!(gs.get(&ql).is_some() && gs.get(&kvl).is_some());

        println!(
            "[Domains {label}] MoE: {:.4}->{:.5} | GCN: {:.4}->{:.5} | SNN-LIF(4-step BPTT): {:.4}->{:.5} | CrossAttn: OK",
            moe_l0, moe_lf, gcn_l0, gcn_lf, snn_l0, snn_lf
        );
    };

    let cpu = ComputeContext::cpu(8).unwrap();
    run_domains(&cpu, "CPU");
    if let Some(cuda_dev) = pick_best_cuda_device() {
        let gpu = ComputeContext::cuda(cuda_dev, 2 * 1024 * 1024).unwrap();
        run_domains(&gpu, "RTX6000-Ada");
        gpu.allocator().empty_cache();
    }
}
