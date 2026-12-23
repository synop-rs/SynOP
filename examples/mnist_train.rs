//! SynOP 입문 예제 (Rust): 손글씨 숫자(28x28) 2층 MLP 학습 · 평가 · 검증.
//!
//! 실행:
//!   CUDA_VISIBLE_DEVICES= cargo run -p synop --example mnist_train

use std::sync::Arc;

use synop_autograd::{AdamW, AdamWConfig, CosineWarmupScheduler, GradEngine, GradPolicy};
use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::{PhiloxRng, RngDomain};
use synop_nn::{Activation, BoundModule, Linear, Sequential, SplitMix64};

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
    model: &BoundModule<Sequential>,
    images: &[Vec<f32>],
    labels: &[u32],
) -> f32 {
    let x = flatten_batch(ctx, images);
    let logits = model
        .forward_infer(ctx, &x)
        .expect("model infer")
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
    let mut model = BoundModule::new(
        Sequential::new(vec![])
            .push(Linear::new_with_bias(&ctx, INPUT_DIM, HIDDEN_DIM, &mut rng1).expect("fc1"))
            .push(Activation::relu())
            .push(Linear::new_with_bias(&ctx, HIDDEN_DIM, NUM_CLASSES, &mut rng2).expect("fc2")),
    );

    let epochs = 6usize;
    let batch_size = 40usize;
    let steps_per_epoch = train_x.len().div_ceil(batch_size);
    let total_steps = epochs * steps_per_epoch;
    let mut opt = AdamW::new(
        Arc::clone(&ctx),
        &model.param_refs(),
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
    let policy = GradPolicy::default()
        .with_clip_l2(5.0)
        .expect("positive max_norm");
    let mut engine = GradEngine::with_policy(Arc::clone(&ctx), policy);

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
            let (loss, _outcome) = model
                .train_step(&mut engine, &mut opt, &xb, |tape, logits| {
                    tape.cross_entropy_loss(logits, &yb)
                })
                .expect("train_step");

            epoch_loss += loss;
            batches += 1;
            global_step += 1;
        }
        let acc = evaluate(&ctx, &model, &eval_x, &eval_y);
        println!(
            "[epoch {epoch}/{epochs}] loss={:.4} eval_acc={:.1}% lr={:.5}",
            epoch_loss / batches as f32,
            acc * 100.0,
            sched.lr_at(global_step - 1)
        );
    }
}
