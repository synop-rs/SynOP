//! Rigorous Statistical, Unbiasedness, Domain-Separation & Stochastic Sampling Verification Suite.
//! Runs 100% on host CPU (`CUDA_VISIBLE_DEVICES=`) with zero external crates.

use synop_compute::{
    ComputeContext, DenseTensor, Generator, GeneratorArg, PhiloxSampler, add_gumbel_noise_f64,
    bernoulli_tensor, multinomial_rows, randn_philox, randn_tensor, randint_vec,
    sample_categorical_probs_f64, sample_gumbel_max_logits, sample_logit_normal_timesteps,
    sample_lossless_residual_f64,
};
use synop_dtype::{Philox4x32, PhiloxKey, PhiloxRng, RngDomain};
use synop_nn::{
    DiffusionStepOptions, DiscreteDiffusionScheduler, FlowChurnConfig, NoiseFlowScheduler,
    NoiseInjectionConfig, PredictionType, RandomSampler, RemaskPolicy, Sampler, SplitMix64,
    VarianceType, WeightedRandomSampler,
};

#[test]
fn l0_philox_open_bounds_lemire_unbiased_and_domain_separation() {
    let key = PhiloxKey::from_seed_domain(2026, RngDomain::TOKEN_SAMPLE);
    let n = 200_000usize;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for i in 0..n {
        let u = Philox4x32::sample_open01_f64(key, i as u64);
        assert!(u > 0.0 && u < 1.0 && u.is_finite(), "open01 violated: {u}");
        sum += u;
        sum_sq += u * u;
    }
    let mean = sum / (n as f64);
    let var = sum_sq / (n as f64) - mean * mean;
    assert!((mean - 0.5).abs() < 0.005, "uniform mean drift: {mean}");
    assert!((var - 1.0 / 12.0).abs() < 0.002, "uniform var drift: {var}");

    // Lemire unbiased bounded integer test on non-power-of-two bound=7 (210,000 draws).
    let mut rng = PhiloxRng::from_seed(777, RngDomain::DATA_SHUFFLE);
    let bound = 7u32;
    let mut counts = [0usize; 7];
    let trials = 210_000usize;
    for _ in 0..trials {
        let v = rng.next_bounded_u32(bound) as usize;
        assert!(v < 7);
        counts[v] += 1;
    }
    let expected = (trials as f64) / 7.0;
    let chi2: f64 = counts
        .iter()
        .map(|&c| {
            let d = (c as f64) - expected;
            (d * d) / expected
        })
        .sum();
    // Chi-squared(df=6) p=0.001 critical value is 22.46.
    assert!(chi2 < 22.46, "Lemire bounded u32 failed chi2={chi2:.2}, counts={counts:?}");

    // Domain separation: identical (seed=42, counter=0) across distinct domains must differ!
    let k_init = PhiloxKey::from_seed_domain_stream(42, RngDomain::DIFFUSION_INIT, 0);
    let k_step = PhiloxKey::from_seed_domain_stream(42, RngDomain::DIFFUSION_STEP, 0);
    let k_dlm = PhiloxKey::from_seed_domain_stream(42, RngDomain::DLM_SAMPLE, 0);
    assert_ne!(Philox4x32::sample_4(k_init, 0), Philox4x32::sample_4(k_step, 0));
    assert_ne!(Philox4x32::sample_4(k_init, 0), Philox4x32::sample_4(k_dlm, 0));
    assert_ne!(Philox4x32::sample_4(k_step, 0), Philox4x32::sample_4(k_dlm, 0));
}

#[test]
fn l1_gaussian_moments_parallel_parity_and_logit_normal_timesteps() {
    let ctx = ComputeContext::cpu(4).expect("cpu ctx");
    let key = PhiloxKey::from_seed_domain(12345, RngDomain::DIFFUSION_INIT);

    // 200,000 samples triggers parallel_for path (`n_pairs >= 4096`).
    let t1 = randn_philox(&ctx, &[200, 1000], key, 0.0, 1.0).unwrap();
    let t2 = randn_philox(&ctx, &[200, 1000], key, 0.0, 1.0).unwrap();
    let v1 = t1.to_f32_vec(&ctx).unwrap();
    let v2 = t2.to_f32_vec(&ctx).unwrap();
    assert_eq!(v1, v2, "parallel randn_philox must be bit-identical across runs");

    let n = v1.len() as f64;
    let mut m1 = 0.0f64;
    let mut m2 = 0.0f64;
    let mut m3 = 0.0f64;
    let mut m4 = 0.0f64;
    for &x in &v1 {
        assert!(x.is_finite());
        let xd = x as f64;
        m1 += xd;
        m2 += xd * xd;
        m3 += xd * xd * xd;
        m4 += xd * xd * xd * xd;
    }
    let mean = m1 / n;
    let var = m2 / n - mean * mean;
    let skew = (m3 / n) / var.powf(1.5);
    let kurt = (m4 / n) / (var * var);
    assert!(mean.abs() < 0.01, "Gaussian mean off: {mean}");
    assert!((var - 1.0).abs() < 0.015, "Gaussian var off: {var}");
    assert!(skew.abs() < 0.04, "Gaussian skew off: {skew}");
    assert!((kurt - 3.0).abs() < 0.08, "Gaussian kurtosis off: {kurt}");

    // Verify upgraded SplitMix64 cached Box-Muller spare matches N(0, 1) moments too.
    let mut sm = SplitMix64::new(999);
    let sv = sm.normal_vec(100_000, 1.0);
    let sm_mean = sv.iter().map(|&x| x as f64).sum::<f64>() / (sv.len() as f64);
    let sm_var = sv.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / (sv.len() as f64)
        - sm_mean * sm_mean;
    assert!(sm_mean.abs() < 0.015 && (sm_var - 1.0).abs() < 0.02);

    // SD3 / Flux Logit-Normal timesteps strictly in (0, 1) with mean shift.
    let ts_zero = sample_logit_normal_timesteps(5000, 0.0, 1.0, 42, 0);
    let ts_pos = sample_logit_normal_timesteps(5000, 1.0, 1.0, 42, 0);
    assert!(ts_zero.iter().all(|&t| t > 0.0 && t < 1.0));
    let avg_zero = ts_zero.iter().map(|&t| t as f64).sum::<f64>() / 5000.0;
    let avg_pos = ts_pos.iter().map(|&t| t as f64).sum::<f64>() / 5000.0;
    assert!((avg_zero - 0.5).abs() < 0.02);
    assert!(avg_pos > 0.65 && avg_pos < 0.78);
}

#[test]
fn l1_gumbel_max_and_categorical_exact_distribution_and_mask_suppression() {
    // Logit 3 (the forbidden MASK token) has huge logit +50.0 -> must NEVER be sampled!
    let logits = [0.2f32, 1.5, -0.7, 50.0, 0.0];
    let temp = 1.2f32;
    let forbid = Some(3u32);

    // Compute exact expected probabilities over unmasked tokens {0, 1, 2, 4}.
    let mut expected = [0.0f64; 5];
    let mut z = 0.0f64;
    for (i, &l) in logits.iter().enumerate() {
        if i != 3 {
            let e = ((l as f64) / (temp as f64)).exp();
            expected[i] = e;
            z += e;
        }
    }
    for e in &mut expected {
        *e /= z;
    }

    // Greedy check (temperature = 0): must select token 1 (highest unmasked), NOT 3+1=4!
    let k0 = PhiloxKey::from_seed_domain(1, RngDomain::DLM_SAMPLE);
    let (greedy_tok, greedy_p) = sample_gumbel_max_logits(&logits, 0.0, forbid, k0).unwrap();
    assert_eq!(greedy_tok, 1);
    assert!(greedy_p > 0.5);

    // Stochastic Gumbel-Max empirical distribution check (40,000 draws).
    let trials = 40_000usize;
    let mut counts = [0usize; 5];
    let base_key = PhiloxKey::from_seed_domain(888, RngDomain::DLM_SAMPLE);
    for t in 0..trials {
        let (tok, prob) =
            sample_gumbel_max_logits(&logits, temp, forbid, base_key.fold_in(t as u64)).unwrap();
        assert_ne!(tok, 3, "forbidden MASK token must NEVER be sampled!");
        assert!((prob as f64 - expected[tok as usize]).abs() < 1e-5);
        counts[tok as usize] += 1;
    }
    assert_eq!(counts[3], 0);
    for i in 0..5 {
        let emp = (counts[i] as f64) / (trials as f64);
        assert!(
            (emp - expected[i]).abs() < 0.008,
            "Gumbel-Max freq mismatch at tok {i}: emp={emp:.4}, expected={:.4}",
            expected[i]
        );
    }

    // Tail-safe categorical check: zero weights never picked, all-zero returns None.
    let mut rng = PhiloxRng::from_seed(55, RngDomain::TOKEN_SAMPLE);
    for _ in 0..1000 {
        assert_eq!(
            sample_categorical_probs_f64(&[0.0, 0.0, 1e-12, 0.0], &mut rng),
            Some(2)
        );
    }
    assert_eq!(
        sample_categorical_probs_f64(&[0.0, -1.0, f64::NAN], &mut rng),
        None
    );
}

#[test]
fn l1_leviathan_speculative_lossless_theorem_empirical_proof() {
    // Prove mathematically that speculative accept/reject + `sample_lossless_residual_f64`
    // reproduces the EXACT target distribution `p` regardless of mismatched draft `q`!
    let p = [0.10f32, 0.45, 0.30, 0.15];
    let q = [0.40f32, 0.25, 0.25, 0.10];
    let q64: Vec<f64> = q.iter().map(|&x| x as f64).collect();

    let mut rng = PhiloxRng::from_seed(202607, RngDomain::SPEC_VERIFY);
    let trials = 60_000usize;
    let mut counts = [0usize; 4];

    for _ in 0..trials {
        let draft_tok = sample_categorical_probs_f64(&q64, &mut rng).unwrap();
        let accept_prob = ((p[draft_tok] as f64) / (q[draft_tok] as f64)).min(1.0);
        let emitted = if rng.next_unit_f64() < accept_prob {
            draft_tok as u32
        } else {
            sample_lossless_residual_f64(&p, Some(&q), draft_tok, q[draft_tok], &mut rng)
        };
        counts[emitted as usize] += 1;
    }

    for i in 0..4 {
        let emp = (counts[i] as f64) / (trials as f64);
        assert!(
            (emp - p[i] as f64).abs() < 0.008,
            "Leviathan losslessness violated at tok {i}: emp={emp:.4}, target={:.4}",
            p[i]
        );
    }
}

#[test]
fn l3_dlm_stochastic_unmask_batch_independence_and_tidar_verification() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");
    let mask_id = 3u32;
    let vocab = 8usize;
    let mut sched = DiscreteDiffusionScheduler::llada_default(vocab, mask_id);
    sched.temperature = 1.0;

    // 1. Batch-independent corruption: 8 identical sequences must NOT share identical masks!
    let clean = vec![vec![1, 2, 4, 5, 6, 7, 1, 2, 4, 5, 6, 7]; 8];
    let plens = vec![2usize; 8];
    let ts = vec![0.5f32; 8];
    let batch_out = sched.forward_corrupt_batch(&clean, &plens, &ts, 42, 0);
    let unique_masks: std::collections::HashSet<Vec<bool>> =
        batch_out.iter().map(|(_, m)| m.clone()).collect();
    assert!(
        unique_masks.len() >= 6,
        "expected independent batch masks, got only {} unique patterns",
        unique_masks.len()
    );

    // 2. Stochastic reverse_unmask_step: with uniform logits and MASK=+50.0,
    //    different seeds must produce different tokens AND never emit MASK!
    let s = 12usize;
    let mut logits_data = vec![0.0f32; s * vocab];
    for pos in 0..s {
        logits_data[pos * vocab + mask_id as usize] = 50.0; // adversary tries to force MASK!
    }
    let logits_t = DenseTensor::from_f32_slice(&ctx, &[1, s as i64, vocab as i64], &logits_data).unwrap();
    let cur = vec![vec![1, 2, mask_id, mask_id, mask_id, mask_id, mask_id, mask_id, mask_id, mask_id, mask_id, mask_id]];

    let out_a = sched.reverse_unmask_step(&ctx, &logits_t, &cur, 2, 0, 1, 1001).unwrap();
    let out_b = sched.reverse_unmask_step(&ctx, &logits_t, &cur, 2, 0, 1, 2002).unwrap();
    assert!(!out_a.next_tokens[0][2..].contains(&mask_id));
    assert!(!out_b.next_tokens[0][2..].contains(&mask_id));
    assert_ne!(
        out_a.next_tokens[0][2..], out_b.next_tokens[0][2..],
        "DLM temperature=1.0 must sample stochastically instead of always returning argmax!"
    );

    // Random remask policy uses domain-separated Philox (no XOR collision).
    sched.remask_policy = RemaskPolicy::Random;
    let out_r1 = sched.reverse_unmask_step(&ctx, &logits_t, &cur, 2, 0, 4, 42).unwrap();
    let out_r2 = sched.reverse_unmask_step(&ctx, &logits_t, &cur, 2, 1, 4, 42).unwrap();
    assert!(out_r1.newly_unmasked_total > 0 && out_r2.newly_unmasked_total > 0);

    // 3. TiDAR dual verify + draft with lossless residual correction.
    let tidar = DiscreteDiffusionScheduler::tidar_default(vocab, mask_id);
    let mut t_logits = vec![-10.0f32; 6 * vocab];
    for pos in 0..6 {
        t_logits[pos * vocab + 5] = 4.0;
        t_logits[pos * vocab + 6] = 3.5;
        t_logits[pos * vocab + mask_id as usize] = 50.0; // masked out in draft!
    }
    let t_logits_tensor = DenseTensor::from_f32_slice(&ctx, &[1, 6, vocab as i64], &t_logits).unwrap();
    let outcome = tidar
        .tidar_verify_and_draft_step(&ctx, &t_logits_tensor, &[0, 0], &[0.99, 0.99], 4, 777)
        .unwrap();
    // Draft token 0 has near-zero target prob -> rejected and replaced from residual {5, 6}!
    assert_eq!(outcome.accepted_count, 0);
    assert!(outcome.committed_tokens[0] == 5 || outcome.committed_tokens[0] == 6);
    assert_eq!(outcome.next_draft_block.len(), 2);
    assert!(!outcome.next_draft_block.contains(&mask_id));
}

#[test]
fn l3_diffusion_domain_separation_and_dataloader_samplers() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");

    // Verify initial noise x_T(seed=42, ctr=0) and DDPM step(seed=42, ctr=0) are strictly distinct!
    let sched = NoiseFlowScheduler::ddim_default(100, 1.0).unwrap();
    let x_init = NoiseFlowScheduler::sample_gaussian(&ctx, &[1, 256], 42, 0).unwrap();
    let zero_eps = DenseTensor::zeros_f32(&ctx, &[1, 256]).unwrap();
    let x_next = sched
        .step(&ctx, &zero_eps, 0.5, 0.4, &x_init, Some((42, 0)))
        .unwrap();
    let v_init = x_init.to_f32_vec(&ctx).unwrap();
    let v_next = x_next.to_f32_vec(&ctx).unwrap();
    // Compute Pearson correlation between x_init and added noise (x_next - c * x_init):
    // If step(0) collided with init(0), correlation would be +1.0!
    let ab_t = sched.alpha_bar(0.5);
    let ab_prev = sched.alpha_bar(0.4);
    let c = (ab_prev / ab_t).sqrt();
    let added: Vec<f64> = v_init
        .iter()
        .zip(v_next.iter())
        .map(|(&xi, &xn)| (xn as f64) - (c as f64) * (xi as f64))
        .collect();
    let dot: f64 = v_init
        .iter()
        .zip(added.iter())
        .map(|(&xi, &a)| (xi as f64) * a)
        .sum();
    let n1 = v_init.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let n2 = added.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let corr = dot / (n1 * n2).max(1e-12);
    assert!(
        corr.abs() < 0.25,
        "DIFFUSION_INIT and DIFFUSION_STEP collided! corr={corr:.3}"
    );

    // RandomSampler: valid unbiased permutation & distinct epochs.
    let rs = RandomSampler { seed: 2026 };
    let e0 = rs.indices(64, 0);
    let e1 = rs.indices(64, 1);
    assert_ne!(e0, e1);
    let mut s0 = e0.clone();
    s0.sort_unstable();
    assert_eq!(s0, (0..64).collect::<Vec<_>>());

    // WeightedRandomSampler: edge cases (empty / all-zero) + zero-weight exclusion + WOR.
    let empty_w = WeightedRandomSampler {
        weights: vec![],
        num_samples: 10,
        seed: 1,
    };
    assert!(empty_w.indices(0, 0).is_empty());

    let zero_w = WeightedRandomSampler {
        weights: vec![0.0, 0.0, 0.0],
        num_samples: 10,
        seed: 1,
    };
    assert!(zero_w.indices(3, 0).is_empty());

    let ws = WeightedRandomSampler {
        weights: vec![0.0, 1.0, 0.0, 3.0, 6.0],
        num_samples: 50_000,
        seed: 99,
    };
    let draws = ws.indices(5, 0);
    let mut hist = [0usize; 5];
    for d in draws {
        hist[d] += 1;
    }
    assert_eq!(hist[0], 0, "zero-weight index 0 must never be drawn");
    assert_eq!(hist[2], 0, "zero-weight index 2 must never be drawn");
    assert!(((hist[1] as f64) / 50_000.0 - 0.1).abs() < 0.01);
    assert!(((hist[3] as f64) / 50_000.0 - 0.3).abs() < 0.01);
    assert!(((hist[4] as f64) / 50_000.0 - 0.6).abs() < 0.01);

    // Without replacement (Efraimidis-Spirakis / Gumbel-Top-k): exactly 3 distinct positive indices!
    let wor_sampler = WeightedRandomSampler {
        weights: vec![0.0, 1.0, 0.0, 3.0, 6.0],
        num_samples: 3,
        seed: 99,
    };
    let wor = wor_sampler.sample_without_replacement(0);
    assert_eq!(wor.len(), 3);
    let wor_set: std::collections::HashSet<usize> = wor.into_iter().collect();
    assert_eq!(wor_set, [1, 3, 4].into_iter().collect());

    // PhiloxSampler fork independence check.
    let s_base = PhiloxSampler::from_seed(42, RngDomain::WEIGHT_INIT);
    let mut fa = s_base.fork(0);
    let mut fb = s_base.fork(1);
    assert_ne!(fa.next_u64(), fb.next_u64());
}

#[test]
fn pytorch_generator_fork_rng_diffusers_randn_tensor_and_multinomial() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");

    // 1. PyTorch `Generator` state snapshot/restore & `with_forked_rng` (`torch.random.fork_rng`)
    let mut g = Generator::manual_seed(2026);
    let state_before = g.get_state();
    let x1 = randn_tensor(&ctx, &[2, 8], GeneratorArg::Single(&mut g))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let x2 = randn_tensor(&ctx, &[2, 8], GeneratorArg::Single(&mut g))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_ne!(x1, x2, "consecutive draws from Generator must advance counter");

    g.set_state(state_before);
    let x1_replay = randn_tensor(&ctx, &[2, 8], GeneratorArg::Single(&mut g))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_eq!(x1, x1_replay, "set_state must replay bit-identically");

    let state_mid = g.get_state();
    let forked_draw = g.with_forked_rng(|fg| {
        randn_tensor(&ctx, &[2, 8], GeneratorArg::Single(fg))
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap()
    });
    assert_eq!(g.get_state(), state_mid, "with_forked_rng must restore exact state");
    let after_fork = randn_tensor(&ctx, &[2, 8], GeneratorArg::Single(&mut g))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_eq!(forked_draw, after_fork);

    // 2. HuggingFace `diffusers::randn_tensor` batch-generator invariance:
    //    `Batch(&mut [g0, g1, g2, g3])` must match 4 independent `Single(&mut g_b)` bit-for-bit!
    let seeds = [101u64, 202, 303, 404];
    let mut batch_gens: Vec<Generator> = seeds.iter().map(|&s| Generator::manual_seed(s)).collect();
    let batch_t = randn_tensor(&ctx, &[4, 2, 8], GeneratorArg::Batch(&mut batch_gens))
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    for (b, &s) in seeds.iter().enumerate() {
        let mut single_g = Generator::manual_seed(s);
        let single_t = randn_tensor(&ctx, &[1, 2, 8], GeneratorArg::Single(&mut single_g))
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert_eq!(
            &batch_t[b * 16..(b + 1) * 16],
            &single_t[..],
            "diffusers randn_tensor Batch slice {b} must match Single bit-for-bit"
        );
    }

    // 3. `randint_vec`, `bernoulli_tensor`, and `torch.multinomial` (`multinomial_rows`)
    let mut g_int = Generator::manual_seed(77);
    let ints = randint_vec(10, 20, 500, &mut g_int).unwrap();
    assert!(ints.iter().all(|&v| (10..20).contains(&v)));

    let p_t = DenseTensor::from_f32_slice(&ctx, &[4], &[0.0, 1.0, 0.5, 0.5]).unwrap();
    let b_out = bernoulli_tensor(&ctx, &p_t, &mut g_int)
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_eq!(b_out[0], 0.0);
    assert_eq!(b_out[1], 1.0);

    let probs = [0.0f32, 0.2, 0.3, 0.5, 0.1, 0.0, 0.9, 0.0];
    let draws_wor = multinomial_rows(&probs, 2, 4, 2, false, &mut g_int).unwrap();
    assert_eq!(draws_wor[0].len(), 2);
    assert_ne!(draws_wor[0][0], draws_wor[0][1]);
    assert!(draws_wor[0].iter().all(|&i| i != 0));
    assert_eq!(draws_wor[1].iter().copied().collect::<std::collections::HashSet<_>>(), [0, 2].into_iter().collect());
    assert!(multinomial_rows(&probs, 2, 4, 3, false, &mut g_int).is_err());
}

#[test]
fn diffusers_offset_noise_input_perturbation_v_prediction_and_llada_schedule() {
    let ctx = ComputeContext::cpu(2).expect("cpu ctx");

    // 1. Diffusers Offset Noise + Input Perturbation (`prepare_training_noise`)
    let clean = DenseTensor::from_f32_slice(&ctx, &[2, 2, 4], &[0.5f32; 16]).unwrap();
    let mut g = Generator::manual_seed(555);
    let (in_noise, tgt_noise) = NoiseFlowScheduler::prepare_training_noise(
        &ctx,
        &clean,
        NoiseInjectionConfig {
            noise_offset: 0.1,
            input_perturbation: 0.15,
        },
        GeneratorArg::Single(&mut g),
    )
    .unwrap();
    let in_v = in_noise.to_f32_vec(&ctx).unwrap();
    let tgt_v = tgt_noise.to_f32_vec(&ctx).unwrap();
    assert_ne!(in_v, tgt_v, "input_perturbation must perturb forward input noise relative to target");

    // 2. Per-batch `add_noise_batch` with distinct timesteps [0.0, 1.0] on RectifiedFlow
    let rf = NoiseFlowScheduler::rectified_flow(1.0).unwrap();
    let x_t_rf = rf.add_noise_batch(&ctx, &clean, &tgt_noise, &[0.0, 1.0]).unwrap();
    let x_t_v = x_t_rf.to_f32_vec(&ctx).unwrap();
    // Batch 0 has t=0.0 -> clean_x0[0]; Batch 1 has t=1.0 -> tgt_noise[1]!
    assert!(x_t_v[..8].iter().all(|&v| (v - 0.5).abs() < 1e-6));
    for i in 0..8 {
        assert!((x_t_v[8 + i] - tgt_v[8 + i]).abs() < 1e-6);
    }

    // 3. Exact `VPrediction` algebraic round-trip on DDIM (eta=0):
    //    If model predicts exact `v = get_velocity(x_0, eps, [t])`, step_ex to t_next=0 recovers x_0!
    let ddim = NoiseFlowScheduler::ddim_default(100, 0.0).unwrap();
    let t_b = [0.6f32, 0.3f32];
    let x_noisy = ddim.add_noise_batch(&ctx, &clean, &tgt_noise, &t_b).unwrap();
    let v_true = ddim.get_velocity(&ctx, &clean, &tgt_noise, &t_b).unwrap();

    // Verify per-sample single-t step_ex with `PredictionType::VPrediction` recovers clean `0.5`!
    let clean_1 = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4], &[0.5f32; 8]).unwrap();
    let eps_1 = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4], &tgt_v[..8]).unwrap();
    let x_t1 = ddim.add_noise_batch(&ctx, &clean_1, &eps_1, &[0.6]).unwrap();
    let v_1 = ddim.get_velocity(&ctx, &clean_1, &eps_1, &[0.6]).unwrap();
    let x_rec = ddim
        .step_ex(
            &ctx,
            &v_1,
            0.6,
            0.0,
            &x_t1,
            DiffusionStepOptions {
                prediction_type: PredictionType::VPrediction,
                variance_type: VarianceType::FixedSmall,
                clip_sample: Some(1.0),
                ..DiffusionStepOptions::default()
            },
            GeneratorArg::DefaultSeed(1),
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert!(
        x_rec.iter().all(|&v| (v - 0.5).abs() < 1e-4),
        "VPrediction exact velocity must recover clean_x0=0.5, got {x_rec:?}"
    );
    let _ = (x_noisy, v_true);

    // 4. FlowMatch Karras `s_churn` stochasticity + Imagen `dynamic_thresholding_ratio`
    let mut g_churn = Generator::manual_seed(909);
    let zero_v = DenseTensor::zeros_f32(&ctx, &[1, 2, 4]).unwrap();
    let x_det = rf
        .step_ex(
            &ctx,
            &zero_v,
            0.5,
            0.25,
            &clean_1,
            DiffusionStepOptions::default(),
            GeneratorArg::DefaultSeed(1),
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    let x_sto = rf
        .step_ex(
            &ctx,
            &zero_v,
            0.5,
            0.25,
            &clean_1,
            DiffusionStepOptions {
                flow_churn: FlowChurnConfig {
                    s_churn: 20.0,
                    s_tmin: 0.05,
                    s_tmax: 0.95,
                    s_noise: 1.0,
                },
                num_inference_steps: 20,
                ..DiffusionStepOptions::default()
            },
            GeneratorArg::Single(&mut g_churn),
        )
        .unwrap()
        .to_f32_vec(&ctx)
        .unwrap();
    assert_ne!(x_det, x_sto, "FlowChurnConfig s_churn > 0 must inject stochastic noise");

    // 5. Official LLaDA `get_num_transfer_tokens` & overflow-free `add_gumbel_noise_f64`
    assert_eq!(DiscreteDiffusionScheduler::get_num_transfer_tokens(10, 4), vec![3, 3, 2, 2]);
    assert_eq!(DiscreteDiffusionScheduler::get_num_transfer_tokens(7, 3), vec![3, 2, 2]);
    let big_logits = [1000.0f32, 999.0, 998.0];
    let perturbed = add_gumbel_noise_f64(
        &big_logits,
        1.0,
        PhiloxKey::from_seed_domain(42, RngDomain::DLM_SAMPLE),
    );
    assert!(perturbed.iter().all(|v| v.is_finite()), "log-space f64 Gumbel must not overflow at logit=1000");
}
