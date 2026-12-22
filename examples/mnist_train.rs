//! SynOP 입문 예제 (Rust): 손글씨 숫자(28x28) 2층 MLP 학습 · 평가 · 검증.
//!
//! 실행:
//!   CUDA_VISIBLE_DEVICES= cargo run -p synop --example mnist_train

use std::sync::Arc;

use synop_autograd::{AdamW, AdamWConfig, CosineWarmupScheduler, Tape, VerifiedGrads};
use synop_compute::{ComputeContext, DenseTensor, activation, ActivationOp};
use synop_dtype::{PhiloxRng, PositiveF32, RngDomain};
use synop_nn::{Linear, SplitMix64};

const INPUT_DIM: usize = 28 * 28;
const HIDDEN_DIM: usize = 64;
const NUM_CLASSES: usize = 10;

fn make_synthetic_digits(count: usize, seed: u64) -> (Vec<Vec<f32>>, Vec<u32>) {
    let mut rng = PhiloxRng::from_seed(seed, RngDomain::DATA_SHUFFLE);
    let mut images = Vec::with_capacity(count);
    let mut labels = Vec::with_capacity(count);

    for i in 0..count {
        let label = i % NUM_CLASSES;
        let band_row = (label * 2) % 24;
        let band_col = (label * 5) % 20;
        let mut pixels = vec![0.0f32; INPUT_DIM];
        for r in 0..28 {
            for c in 0..28 {
                let mut val = 0.0f32;
                if r >= band_row && r < band_row + 4 && c >= band_col && c < band_col + 8 {
                    val = 0.9;
                } else if r == (label * 2 + c) % 28 {
                    val = 0.35;
                }
                let noise = (rng.next_unit_f32() - 0.5) * 0.1;
                pixels[r * 28 + c] = (val + noise).clamp(0.0, 1.0);
            }
        }
        images.push(pixels);
        labels.push(label as u32);
    }
    (images, labels)
}

fn flatten_batch(ctx: &ComputeContext, samples: &[Vec<f32>]) -> DenseTensor {
    let mut flat = Vec::with_capacity(samples.len() * INPUT_DIM);
    for s in samples {
        flat.extend_from_slice(s);
    }
    DenseTensor::from_f32_slice(ctx, &[samples.len() as i64, INPUT_DIM as i64], &flat)
        .expect("failed to build input batch")
}

fn evaluate(
    ctx: &ComputeContext,
    fc1: &Linear,
    fc2: &Linear,
    images: &[Vec<f32>],
    labels: &[u32],
) -> f32 {
    let x = flatten_batch(ctx, images);
    let h = fc1.forward_infer(ctx, &x).expect("fc1 forward");
    let h_relu = activation(ctx, &h, ActivationOp::Relu).expect("relu");
    let logits = fc2
        .forward_infer(ctx, &h_relu)
        .expect("fc2 forward")
        .to_f32_vec(ctx)
        .expect("logits to host");

    let mut correct = 0usize;
    for (row_idx, &label) in labels.iter().enumerate() {
        let row = &logits[row_idx * NUM_CLASSES..(row_idx + 1) * NUM_CLASSES];
        let pred = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        if pred == label as usize {
            correct += 1;
        }
    }
    correct as f32 / labels.len().max(1) as f32
}

fn main() {
    let ctx: Arc<ComputeContext> = ComputeContext::cpu(4).expect("cpu context");
    let (train_x, train_y) = make_synthetic_digits(400, 42);
    let (eval_x, eval_y) = make_synthetic_digits(100, 1024);

    let mut rng1 = SplitMix64::new(7);
    let mut rng2 = SplitMix64::new(13);
    let mut fc1 = Linear::new_with_bias(&ctx, INPUT_DIM, HIDDEN_DIM, &mut rng1).expect("fc1");
    let mut fc2 = Linear::new_with_bias(&ctx, HIDDEN_DIM, NUM_CLASSES, &mut rng2).expect("fc2");

    let mut w1 = fc1.weight.clone();
    let mut b1 = fc1.bias.clone().expect("fc1 bias");
    let mut w2 = fc2.weight.clone();
    let mut b2 = fc2.bias.clone().expect("fc2 bias");

    let epochs = 6usize;
    let batch_size = 40usize;
    let steps_per_epoch = train_x.len().div_ceil(batch_size);
    let total_steps = epochs * steps_per_epoch;
    let mut opt = AdamW::new(
        Arc::clone(&ctx),
        &[&w1, &b1, &w2, &b2],
        AdamWConfig {
            lr: 0.01,
            weight_decay: 0.0,
            ..Default::default()
        },
    )
    .expect("adamw");
    let sched = CosineWarmupScheduler {
        base_lr: 0.01,
        min_lr: 0.001,
        warmup_steps: 5,
        total_steps,
    };
    let max_norm = PositiveF32::try_new(5.0).expect("positive max_norm");

    let mut global_step = 0usize;
    for epoch in 1..=epochs {
        let mut epoch_loss = 0.0f32;
        let mut batches = 0usize;
        for start in (0..train_x.len()).step_by(batch_size) {
            let end = (start + batch_size).min(train_x.len());
            let xb = flatten_batch(&ctx, &train_x[start..end]);
            let yb = DenseTensor::from_u32_slice(
                &ctx,
                &[(end - start) as i64],
                &train_y[start..end],
            )
            .expect("labels");

            opt.set_lr(sched.lr_at(global_step));
            fc1.weight = w1.clone();
            fc1.bias = Some(b1.clone());
            fc2.weight = w2.clone();
            fc2.bias = Some(b2.clone());

            let mut tape = Tape::new(Arc::clone(&ctx));
            let tx = tape.leaf(xb, false);
            let mut leaves1 = Vec::new();
            let mut leaves2 = Vec::new();
            let h = fc1.forward_train(&mut tape, &tx, &mut leaves1).expect("fc1 train");
            let h_relu = tape.relu(&h).expect("relu");
            let logits = fc2.forward_train(&mut tape, &h_relu, &mut leaves2).expect("fc2 train");
            let (loss, loss_id) = tape.cross_entropy_loss(&logits, &yb).expect("ce loss");
            let grads = tape.backward_from_loss(loss_id).expect("backward");

            let mut g_vec = vec![
                grads.get(&leaves1[0]).expect("gw1").clone(),
                grads.get(&leaves1[1]).expect("gb1").clone(),
                grads.get(&leaves2[0]).expect("gw2").clone(),
                grads.get(&leaves2[1]).expect("gb2").clone(),
            ];
            let verified = VerifiedGrads::clip_and_verify(&ctx, &mut g_vec, max_norm)
                .expect("finite gradients");
            opt.step(&mut [&mut w1, &mut b1, &mut w2, &mut b2], &verified.as_slice().iter().collect::<Vec<_>>())
                .expect("adamw step");

            epoch_loss += loss;
            batches += 1;
            global_step += 1;
        }
        fc1.weight = w1.clone();
        fc1.bias = Some(b1.clone());
        fc2.weight = w2.clone();
        fc2.bias = Some(b2.clone());
        let acc = evaluate(&ctx, &fc1, &fc2, &eval_x, &eval_y);
        println!(
            "[epoch {epoch}/{epochs}] loss={:.4} eval_acc={:.1}% lr={:.5}",
            epoch_loss / batches as f32,
            acc * 100.0,
            sched.lr_at(global_step - 1)
        );
    }
}
