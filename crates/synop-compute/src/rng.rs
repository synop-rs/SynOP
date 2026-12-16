#![forbid(unsafe_code)]

//! L1 Unified Counter-Based Distribution & Stochastic Sampling Engine (`synop-compute::rng`).
//!
//! Single source of truth for all continuous & discrete random sampling across SynOP:
//! - [`PhiloxSampler`]: 53-bit `f64` paired Box-Muller Gaussian (caches `sin` spare — 2× faster
//!   and smooth `±8.6σ` tails), exact Gumbel(0, 1), Exponential, and Logit-Normal (SD3/Flux/Wan/Pi0).
//! - Exact 53-bit Categorical CDF inversion ([`sample_categorical_probs_f64`]) with tail-safe
//!   rounding (never silently falls back to token `0`).
//! - Exact Gumbel-Max stochastic logit sampling ([`sample_gumbel_max_logits`]) supporting
//!   `temperature == 0` greedy, `temperature > 0` stochastic, and pre-softmax forbidden token masking
//!   (e.g., DLM `[MASK]` suppression).
//! - Exact Leviathan et al. lossless speculative residual sampling ([`sample_lossless_residual_f64`]).
//! - Counter-based tensor generators ([`randn_philox`], [`rand_uniform_philox`],
//!   [`rand_rademacher_philox`], [`sample_logit_normal_timesteps`]) parallelized across
//!   `CpuWorkStealingPool` with bit-identical results across CPU/GPU devices.

use synop_dtype::{Philox4x32, PhiloxKey, PhiloxRng, RngDomain};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Stateful distribution sampler wrapping L0 [`PhiloxRng`] with cached Box-Muller spare.
#[derive(Debug, Clone, Copy)]
pub struct PhiloxSampler {
    rng: PhiloxRng,
    normal_spare: Option<f64>,
}

impl PhiloxSampler {
    #[inline]
    pub const fn from_key(key: PhiloxKey) -> Self {
        Self {
            rng: PhiloxRng::from_key(key),
            normal_spare: None,
        }
    }

    #[inline]
    pub const fn from_seed(seed: u64, domain_tag: u64) -> Self {
        Self {
            rng: PhiloxRng::from_seed(seed, domain_tag),
            normal_spare: None,
        }
    }

    #[inline]
    pub const fn fork(&self, sub_tag: u64) -> Self {
        Self {
            rng: self.rng.fork(sub_tag),
            normal_spare: None,
        }
    }

    #[inline]
    pub fn rng_mut(&mut self) -> &mut PhiloxRng {
        &mut self.rng
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.rng.next_u32()
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    #[inline]
    pub fn next_unit_f64(&mut self) -> f64 {
        self.rng.next_unit_f64()
    }

    #[inline]
    pub fn next_open01_f64(&mut self) -> f64 {
        self.rng.next_open01_f64()
    }

    #[inline]
    pub fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        self.rng.next_bounded_u64(bound)
    }

    #[inline]
    pub fn next_rademacher_f64(&mut self) -> f64 {
        self.rng.next_rademacher_f64()
    }

    /// Standard normal `N(0, 1)` in full 53-bit `f64` via paired Box-Muller transform.
    /// Caches the `sin(theta)` companion draw so zero entropy is wasted.
    #[inline]
    pub fn next_normal_f64(&mut self) -> f64 {
        if let Some(spare) = self.normal_spare.take() {
            return spare;
        }
        let u1 = self.rng.next_open01_f64();
        let u2 = self.rng.next_open01_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = core::f64::consts::TAU * u2;
        self.normal_spare = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Standard normal `N(0, 1)` cast cleanly from 53-bit Box-Muller to `f32`.
    #[inline]
    pub fn next_normal_f32(&mut self) -> f32 {
        self.next_normal_f64() as f32
    }

    /// Standard `Gumbel(0, 1)` sample: `-ln(-ln(u))` on strict open `(0, 1)` 53-bit `f64`.
    #[inline]
    pub fn next_gumbel_f64(&mut self) -> f64 {
        let u = self.rng.next_open01_f64();
        -(-u.ln()).ln()
    }

    /// Standard `Gumbel(0, 1)` cast to `f32`.
    #[inline]
    pub fn next_gumbel_f32(&mut self) -> f32 {
        self.next_gumbel_f64() as f32
    }

    /// Standard `Exponential(1)` sample: `-ln(u)` on strict open `(0, 1)`.
    #[inline]
    pub fn next_exp1_f64(&mut self) -> f64 {
        -self.rng.next_open01_f64().ln()
    }

    /// Logit-Normal timestep in `(0, 1)`: `sigmoid(mean + std * N(0, 1))`
    /// (SD3 / Flux / Wan / Pi0 Rectified Flow training distribution).
    #[inline]
    pub fn next_logit_normal_f32(&mut self, mean: f32, std: f32) -> f32 {
        let z = (mean as f64) + (std as f64) * self.next_normal_f64();
        (1.0 / (1.0 + (-z).exp())) as f32
    }

    /// Fills a `Vec<f32>` of length `len` with `N(0, std^2)` samples.
    pub fn normal_vec_f32(&mut self, len: usize, std: f32) -> Vec<f32> {
        let s = std as f64;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push((self.next_normal_f64() * s) as f32);
        }
        out
    }

    /// Weighted sampling WITHOUT replacement using exact Efraimidis-Spirakis / Gumbel-Top-k
    /// keys (`ln(w_i) + Gumbel_i`). Returns up to `k` distinct indices with positive weights.
    pub fn weighted_sample_without_replacement(&mut self, weights: &[f64], k: usize) -> Vec<usize> {
        if k == 0 || weights.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(usize, f64)> = weights
            .iter()
            .enumerate()
            .filter_map(|(idx, &w)| {
                if w.is_finite() && w > 0.0 {
                    Some((idx, w.ln() + self.next_gumbel_f64()))
                } else {
                    None
                }
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        scored.into_iter().map(|(idx, _)| idx).collect()
    }
}

/// Exact 53-bit `f64` categorical draw from unnormalized non-negative weights/probabilities.
///
/// Never silently falls back to index `0` on floating-point tail rounding; always returns the
/// last positive-probability index if `u` lands on the final rounding edge, or `None` if all
/// weights are non-positive/NaN.
pub fn sample_categorical_probs_f64(probs: &[f64], rng: &mut PhiloxRng) -> Option<usize> {
    let mut total = 0.0f64;
    let mut last_pos: Option<usize> = None;
    for (i, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            total += p;
            last_pos = Some(i);
        }
    }
    let fallback = last_pos?;
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let u = rng.next_unit_f64() * total;
    let mut acc = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            acc += p;
            if u < acc {
                return Some(i);
            }
        }
    }
    Some(fallback)
}

/// Exact stateless Gumbel-Max / Greedy sampler for a single position's `logits` vector.
///
/// - Masks `forbidden_token` (e.g. DLM `[MASK]`) to `-inf` BEFORE softmax/sampling so it can
///   never be emitted and never corrupts the probability distribution.
/// - When `temperature <= 1e-6`: exact greedy argmax.
/// - When `temperature > 1e-6`: exact 53-bit `Gumbel(0, 1)` perturbation (`logits[v] / T + G_v`),
///   mathematically identical to `Categorical(softmax(logits / T))`!
/// - Returns `(sampled_token_id, true_softmax_prob_of_sampled_token)` so LLaDA / MDLM /
///   DiffusionGemma low-confidence remasking scores the *actually sampled* token!
pub fn sample_gumbel_max_logits(
    logits: &[f32],
    temperature: f32,
    forbidden_token: Option<u32>,
    key: PhiloxKey,
) -> ComputeResult<(u32, f32)> {
    if logits.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "sample_gumbel_max_logits received empty logits",
        ));
    }
    let forbid = forbidden_token.map(|t| t as usize);
    let inv_t = if temperature > 1e-6 {
        1.0f64 / (temperature as f64)
    } else {
        1.0f64
    };

    // Pass 1: find max valid scaled logit for numerically stable softmax.
    let mut max_scaled = f64::NEG_INFINITY;
    let mut greedy_idx: Option<usize> = None;
    for (v, &l) in logits.iter().enumerate() {
        if forbid == Some(v) || !l.is_finite() {
            continue;
        }
        let s = (l as f64) * inv_t;
        if s > max_scaled {
            max_scaled = s;
            greedy_idx = Some(v);
        }
    }
    let greedy = greedy_idx.ok_or(ComputeError::InvalidArgument(
        "sample_gumbel_max_logits: all tokens masked or non-finite",
    ))?;

    // Compute exact log_z in f64 over unmasked tokens.
    let mut sum_exp = 0.0f64;
    for (v, &l) in logits.iter().enumerate() {
        if forbid == Some(v) || !l.is_finite() {
            continue;
        }
        sum_exp += ((l as f64) * inv_t - max_scaled).exp();
    }
    let log_z = max_scaled + sum_exp.ln();

    let chosen = if temperature <= 1e-6 {
        greedy
    } else {
        // Exact Gumbel-Max in f64 using 53-bit Philox open-(0,1) draws.
        let mut best_score = f64::NEG_INFINITY;
        let mut best_v = greedy;
        for (v, &l) in logits.iter().enumerate() {
            if forbid == Some(v) || !l.is_finite() {
                continue;
            }
            let u = Philox4x32::sample_open01_f64(key, v as u64);
            let gumbel = -(-u.ln()).ln();
            let score = (l as f64) * inv_t + gumbel;
            if score > best_score {
                best_score = score;
                best_v = v;
            }
        }
        best_v
    };

    let prob = (((logits[chosen] as f64) * inv_t - log_z).exp()).clamp(0.0, 1.0) as f32;
    Ok((chosen as u32, prob))
}

/// Exact Leviathan et al. lossless speculative residual distribution sampler:
/// draws from `norm(max(0, p_target - q_draft))` using 53-bit `f64` precision.
///
/// - When `draft_dist_opt = Some(q_vec)`: uses exact full-vocabulary `max(0, p[v] - q[v])`.
/// - When `draft_dist_opt = None`: subtracts `rejected_q` at `rejected_tok` (single-token fallback).
/// - If residual mass is zero (numerical degenerate case), safely falls back to target argmax
///   (never silent token `0`).
pub fn sample_lossless_residual_f64(
    target_probs: &[f32],
    draft_dist_opt: Option<&[f32]>,
    rejected_tok: usize,
    rejected_q: f32,
    rng: &mut PhiloxRng,
) -> u32 {
    if target_probs.is_empty() {
        return 0;
    }
    let mut residual = Vec::with_capacity(target_probs.len());
    let mut sum = 0.0f64;
    if let Some(q_vec) = draft_dist_opt {
        for (i, &p) in target_probs.iter().enumerate() {
            let q = q_vec.get(i).copied().unwrap_or(0.0);
            let r = ((p as f64) - (q as f64)).max(0.0);
            sum += r;
            residual.push(r);
        }
    } else {
        for (i, &p) in target_probs.iter().enumerate() {
            let r = if i == rejected_tok {
                ((p as f64) - (rejected_q as f64)).max(0.0)
            } else {
                (p as f64).max(0.0)
            };
            sum += r;
            residual.push(r);
        }
    }

    if sum > 1e-12 {
        if let Some(idx) = sample_categorical_probs_f64(&residual, rng) {
            return idx as u32;
        }
    }
    target_probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn checked_shape_numel(shape: &[i64]) -> ComputeResult<usize> {
    if shape.is_empty() {
        return Err(ComputeError::InvalidArgument("RNG tensor shape must be non-empty"));
    }
    shape.iter().try_fold(1usize, |acc, &d| {
        if d <= 0 {
            Err(ComputeError::InvalidArgument("RNG tensor dims must be > 0"))
        } else {
            acc.checked_mul(d as usize)
                .ok_or(ComputeError::InvalidArgument("RNG tensor numel overflow"))
        }
    })
}

/// Stateless counter-based `N(mean, std^2)` tensor generator powered by L0 [`Philox4x32`]
/// and 53-bit paired Box-Muller (parallelized on CPU, bit-exact across CPU/GPU!).
pub fn randn_philox(
    ctx: &ComputeContext,
    shape: &[i64],
    key: PhiloxKey,
    mean: f32,
    std: f32,
) -> ComputeResult<DenseTensor> {
    let numel = checked_shape_numel(shape)?;
    let full_pairs = numel / 2;
    let even_len = full_pairs * 2;
    let mean64 = mean as f64;
    let std64 = std as f64;
    let mut out = vec![0.0f32; numel];

    let fill_pair = |pair_idx: usize, pair: &mut [f32]| {
        // Use 2 Philox blocks (2x u64 -> full 53-bit f64 u1, u2!) so tails
        // reach +-8.6 sigma cleanly with zero truncation artifacts.
        let u1 = Philox4x32::sample_open01_f64(key, (pair_idx as u64) * 2);
        let u2 = Philox4x32::sample_open01_f64(key, (pair_idx as u64) * 2 + 1);
        let r = (-2.0 * u1.ln()).sqrt() * std64;
        let theta = core::f64::consts::TAU * u2;
        pair[0] = (mean64 + r * theta.cos()) as f32;
        pair[1] = (mean64 + r * theta.sin()) as f32;
    };

    if let Some(cpu) = ctx.cpu_device() {
        if full_pairs >= 4096 {
            cpu.pool()
                .parallel_for_chunks_mut(&mut out[..even_len], 2, 2048, fill_pair);
        } else {
            for (pair_idx, pair) in out[..even_len].chunks_exact_mut(2).enumerate() {
                fill_pair(pair_idx, pair);
            }
        }
    } else {
        for (pair_idx, pair) in out[..even_len].chunks_exact_mut(2).enumerate() {
            fill_pair(pair_idx, pair);
        }
    }

    if numel % 2 == 1 {
        let pair_idx = full_pairs;
        let u1 = Philox4x32::sample_open01_f64(key, (pair_idx as u64) * 2);
        let u2 = Philox4x32::sample_open01_f64(key, (pair_idx as u64) * 2 + 1);
        let r = (-2.0 * u1.ln()).sqrt() * std64;
        let theta = core::f64::consts::TAU * u2;
        out[numel - 1] = (mean64 + r * theta.cos()) as f32;
    }

    DenseTensor::from_f32_slice(ctx, shape, &out)
}

/// Stateless counter-based `Uniform[low, high)` tensor generator via 53-bit L0 [`Philox4x32`].
pub fn rand_uniform_philox(
    ctx: &ComputeContext,
    shape: &[i64],
    key: PhiloxKey,
    low: f32,
    high: f32,
) -> ComputeResult<DenseTensor> {
    let numel = checked_shape_numel(shape)?;
    let lo64 = low as f64;
    let span64 = (high as f64) - lo64;
    let mut out = vec![0.0f32; numel];
    for (i, dst) in out.iter_mut().enumerate() {
        let u = Philox4x32::sample_unit_f64(key, i as u64);
        *dst = (lo64 + u * span64) as f32;
    }
    DenseTensor::from_f32_slice(ctx, shape, &out)
}

/// Stateless counter-based Rademacher `{-1.0, +1.0}` tensor generator via L0 [`Philox4x32`].
pub fn rand_rademacher_philox(
    ctx: &ComputeContext,
    shape: &[i64],
    key: PhiloxKey,
) -> ComputeResult<DenseTensor> {
    let numel = checked_shape_numel(shape)?;
    let mut out = vec![0.0f32; numel];
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = Philox4x32::sample_rademacher_f64(key, i as u64) as f32;
    }
    DenseTensor::from_f32_slice(ctx, shape, &out)
}

/// Generates `count` Logit-Normal timesteps in `(0, 1)` for SD3 / Flux / Wan / Pi0 Rectified Flow
/// training (`t = sigmoid(mean + std * N(0, 1))`) using domain-separated L0 [`PhiloxKey`].
pub fn sample_logit_normal_timesteps(
    count: usize,
    mean: f32,
    std: f32,
    seed: u64,
    step_idx: u64,
) -> Vec<f32> {
    let key = PhiloxKey::from_seed_domain_stream(seed, RngDomain::DIFFUSION_TIMESTEP, step_idx);
    let mut sampler = PhiloxSampler::from_key(key);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(sampler.next_logit_normal_f32(mean, std));
    }
    out
}

// ============================================================================
// PyTorch `torch.Generator` / `fork_rng` + HuggingFace `diffusers::randn_tensor`
// & `torch.multinomial` Production APIs
// ============================================================================

/// Serializable snapshot of a [`Generator`]'s exact PRNG state (`torch.Generator.get_state()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneratorState {
    pub initial_seed: u64,
    pub key: PhiloxKey,
    pub counter: u64,
}

/// PyTorch-compatible stateful, reproducible, fork-safe PRNG (`torch.Generator`).
///
/// Backed by L0 counter-based [`Philox4x32`], so every call advances a deterministic 64-bit
/// counter while guaranteeing bit-identical reproducibility across CPU and accelerators.
#[derive(Debug, Clone)]
pub struct Generator {
    initial_seed: u64,
    key: PhiloxKey,
    counter: u64,
}

impl Generator {
    /// Creates a new generator seeded with `seed` (`torch.Generator().manual_seed(seed)`).
    pub fn manual_seed(seed: u64) -> Self {
        Self {
            initial_seed: seed,
            key: PhiloxKey::from_seed_domain(seed, RngDomain::DIFFUSION_INIT),
            counter: 0,
        }
    }

    /// Creates a generator bound to a specific [`RngDomain`] tag.
    pub fn with_domain(seed: u64, domain_tag: u64) -> Self {
        Self {
            initial_seed: seed,
            key: PhiloxKey::from_seed_domain(seed, domain_tag),
            counter: 0,
        }
    }

    /// Resets seed and counter (`gen.manual_seed(seed)`).
    pub fn reseed(&mut self, seed: u64) -> &mut Self {
        self.initial_seed = seed;
        self.key = PhiloxKey::from_seed_domain(seed, RngDomain::DIFFUSION_INIT);
        self.counter = 0;
        self
    }

    #[inline]
    pub const fn initial_seed(&self) -> u64 {
        self.initial_seed
    }

    /// Snapshots exact state (`torch.Generator.get_state()`).
    #[inline]
    pub const fn get_state(&self) -> GeneratorState {
        GeneratorState {
            initial_seed: self.initial_seed,
            key: self.key,
            counter: self.counter,
        }
    }

    /// Restores a previously saved state (`torch.Generator.set_state(state)`).
    #[inline]
    pub fn set_state(&mut self, state: GeneratorState) {
        self.initial_seed = state.initial_seed;
        self.key = state.key;
        self.counter = state.counter;
    }

    /// Advances the generator atomically and returns a fresh, independent [`PhiloxKey`] for a
    /// single tensor draw (guarantees consecutive calls to `randn_tensor` never overlap).
    #[inline]
    pub fn next_draw_key(&mut self) -> PhiloxKey {
        let c = self.counter;
        self.counter = self.counter.wrapping_add(1);
        self.key.fold_in(c)
    }

    /// Forks an independent child [`Generator`] using cryptographic `fold_in`.
    #[inline]
    pub fn fork(&self, tag: u64) -> Self {
        Self {
            initial_seed: self.initial_seed,
            key: self.key.fold_in(tag),
            counter: 0,
        }
    }

    /// Executes `f` inside a scoped `torch.random.fork_rng`-style snapshot: automatically restores
    /// `self` to its exact pre-call [`GeneratorState`] when `f` returns!
    pub fn with_forked_rng<R, F: FnOnce(&mut Self) -> R>(&mut self, f: F) -> R {
        let saved = self.get_state();
        let res = f(self);
        self.set_state(saved);
        res
    }
}

/// HuggingFace `diffusers::randn_tensor` generator argument:
/// - `DefaultSeed(seed)`: stateless deterministic draw from `(seed, counter=0)`
/// - `Single(&mut Generator)`: advances one generator for the whole tensor
/// - `Batch(&mut [Generator])`: exact Diffusers per-batch generator list (`len == shape[0]`),
///   generating batch slice `b` exclusively from `gens[b]` so batch-of-N is bit-identical to
///   N independent batch-size-1 runs!
pub enum GeneratorArg<'a> {
    DefaultSeed(u64),
    Single(&'a mut Generator),
    Batch(&'a mut [Generator]),
}

/// HuggingFace `diffusers::utils::torch_utils::randn_tensor` equivalent.
///
/// Generates standard normal `N(0, 1)` tensor with full 53-bit Box-Muller precision, supporting
/// either a single [`Generator`] or a per-batch slice `&mut [Generator]` (`len == shape[0]`).
pub fn randn_tensor(
    ctx: &ComputeContext,
    shape: &[i64],
    gen: GeneratorArg<'_>,
) -> ComputeResult<DenseTensor> {
    let numel = checked_shape_numel(shape)?;
    match gen {
        GeneratorArg::DefaultSeed(seed) => {
            let key = PhiloxKey::from_seed_domain(seed, RngDomain::DIFFUSION_INIT);
            randn_philox(ctx, shape, key, 0.0, 1.0)
        }
        GeneratorArg::Single(g) => {
            let key = g.next_draw_key();
            randn_philox(ctx, shape, key, 0.0, 1.0)
        }
        GeneratorArg::Batch(gens) => {
            let batch = shape[0] as usize;
            if gens.len() != batch {
                return Err(ComputeError::InvalidArgument(
                    "randn_tensor Batch generator slice length must match shape[0]",
                ));
            }
            let per_sample = numel / batch;
            let mut out = vec![0.0f32; numel];
            for (b, g) in gens.iter_mut().enumerate() {
                let key = g.next_draw_key();
                let mut sampler = PhiloxSampler::from_key(key);
                let dst = &mut out[b * per_sample..(b + 1) * per_sample];
                for v in dst.iter_mut() {
                    *v = sampler.next_normal_f32();
                }
            }
            DenseTensor::from_f32_slice(ctx, shape, &out)
        }
    }
}

/// PyTorch `torch.randn_like(tensor, generator=...)`.
pub fn randn_like(
    ctx: &ComputeContext,
    template: &DenseTensor,
    gen: GeneratorArg<'_>,
) -> ComputeResult<DenseTensor> {
    let shape: Vec<i64> = template.dims()[..template.rank()]
        .iter()
        .map(|&d| d as i64)
        .collect();
    randn_tensor(ctx, &shape, gen)
}

/// PyTorch `torch.rand(shape, generator=...)` (`Uniform[0, 1)` in 53-bit precision).
pub fn rand_tensor(
    ctx: &ComputeContext,
    shape: &[i64],
    gen: GeneratorArg<'_>,
) -> ComputeResult<DenseTensor> {
    let numel = checked_shape_numel(shape)?;
    match gen {
        GeneratorArg::DefaultSeed(seed) => {
            let key = PhiloxKey::from_seed_domain(seed, RngDomain::DIFFUSION_INIT);
            rand_uniform_philox(ctx, shape, key, 0.0, 1.0)
        }
        GeneratorArg::Single(g) => {
            let key = g.next_draw_key();
            rand_uniform_philox(ctx, shape, key, 0.0, 1.0)
        }
        GeneratorArg::Batch(gens) => {
            let batch = shape[0] as usize;
            if gens.len() != batch {
                return Err(ComputeError::InvalidArgument(
                    "rand_tensor Batch generator slice length must match shape[0]",
                ));
            }
            let per_sample = numel / batch;
            let mut out = vec![0.0f32; numel];
            for (b, g) in gens.iter_mut().enumerate() {
                let key = g.next_draw_key();
                for i in 0..per_sample {
                    out[b * per_sample + i] = Philox4x32::sample_unit_f64(key, i as u64) as f32;
                }
            }
            DenseTensor::from_f32_slice(ctx, shape, &out)
        }
    }
}

/// PyTorch `torch.rand_like(tensor, generator=...)`.
pub fn rand_like(
    ctx: &ComputeContext,
    template: &DenseTensor,
    gen: GeneratorArg<'_>,
) -> ComputeResult<DenseTensor> {
    let shape: Vec<i64> = template.dims()[..template.rank()]
        .iter()
        .map(|&d| d as i64)
        .collect();
    rand_tensor(ctx, &shape, gen)
}

/// PyTorch `torch.randint(low, high, (count,), generator=...)` using Lemire unbiased rejection.
pub fn randint_vec(low: i64, high: i64, count: usize, gen: &mut Generator) -> ComputeResult<Vec<i64>> {
    if high <= low {
        return Err(ComputeError::InvalidArgument("randint_vec requires high > low"));
    }
    let span = (high - low) as u64;
    let key = gen.next_draw_key();
    let mut rng = PhiloxRng::from_key(key);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(low + (rng.next_bounded_u64(span) as i64));
    }
    Ok(out)
}

/// PyTorch `torch.bernoulli(probs, generator=...)` returning `0.0` / `1.0` tensor of same shape.
pub fn bernoulli_tensor(
    ctx: &ComputeContext,
    probs: &DenseTensor,
    gen: &mut Generator,
) -> ComputeResult<DenseTensor> {
    let p_vec = probs.to_f32_vec(ctx)?;
    let key = gen.next_draw_key();
    let mut out = Vec::with_capacity(p_vec.len());
    for (i, &p) in p_vec.iter().enumerate() {
        if !(0.0..=1.0).contains(&p) || !p.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "bernoulli_tensor probabilities must be finite in [0, 1]",
            ));
        }
        let u = Philox4x32::sample_unit_f64(key, i as u64);
        out.push(if u < (p as f64) { 1.0f32 } else { 0.0f32 });
    }
    let shape: Vec<i64> = probs.dims()[..probs.rank()].iter().map(|&d| d as i64).collect();
    DenseTensor::from_f32_slice(ctx, &shape, &out)
}

/// PyTorch `torch.multinomial(input[B, V], num_samples, replacement, generator=...)`.
///
/// - `replacement == true`: exact 53-bit `f64` CDF inversion per draw.
/// - `replacement == false`: exact 53-bit Efraimidis-Spirakis / Gumbel-Top-k (`ln(w) + Gumbel`)
///   requiring at least `num_samples` positive entries per row.
pub fn multinomial_rows(
    probs_2d: &[f32],
    rows: usize,
    cols: usize,
    num_samples: usize,
    replacement: bool,
    gen: &mut Generator,
) -> ComputeResult<Vec<Vec<u32>>> {
    if probs_2d.len() != rows * cols || cols == 0 || num_samples == 0 {
        return Err(ComputeError::InvalidArgument(
            "multinomial_rows invalid shape or num_samples",
        ));
    }
    if !replacement && num_samples > cols {
        return Err(ComputeError::InvalidArgument(
            "multinomial_rows without replacement cannot draw more samples than cols",
        ));
    }
    let draw_key = gen.next_draw_key();
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &probs_2d[r * cols..(r + 1) * cols];
        let mut weights64 = Vec::with_capacity(cols);
        let mut pos_count = 0usize;
        for &w in row {
            if !w.is_finite() || w < 0.0 {
                return Err(ComputeError::InvalidArgument(
                    "multinomial_rows weights must be finite and non-negative",
                ));
            }
            if w > 0.0 {
                pos_count += 1;
            }
            weights64.push(w as f64);
        }
        if pos_count == 0 || (!replacement && pos_count < num_samples) {
            return Err(ComputeError::InvalidArgument(
                "multinomial_rows insufficient positive probability entries in row",
            ));
        }

        let row_key = draw_key.fold_in(r as u64);
        if replacement {
            let mut rng = PhiloxRng::from_key(row_key);
            let mut picks = Vec::with_capacity(num_samples);
            for _ in 0..num_samples {
                let idx = sample_categorical_probs_f64(&weights64, &mut rng).ok_or(
                    ComputeError::InvalidArgument("multinomial_rows zero row mass"),
                )?;
                picks.push(idx as u32);
            }
            out.push(picks);
        } else {
            let mut sampler = PhiloxSampler::from_key(row_key);
            let picks: Vec<u32> = sampler
                .weighted_sample_without_replacement(&weights64, num_samples)
                .into_iter()
                .map(|i| i as u32)
                .collect();
            out.push(picks);
        }
    }
    Ok(out)
}

/// Official `ML-GSAI/LLaDA` (`arXiv:2409.02908`) `float64` Gumbel noise perturbation:
/// `add_gumbel_noise(logits, temperature)` in overflow-free log-space (`logits_f64 / T - ln(-ln(u))`),
/// returning perturbed `f64` scores whose `argmax` is mathematically identical to
/// `argmax(exp(logits_f64) / (-ln(u))^T)` without `exp()` overflow!
pub fn add_gumbel_noise_f64(
    logits: &[f32],
    temperature: f32,
    key: PhiloxKey,
) -> Vec<f64> {
    if temperature <= 1e-6 {
        return logits.iter().map(|&l| l as f64).collect();
    }
    let inv_t = 1.0f64 / (temperature as f64);
    logits
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            if !l.is_finite() {
                l as f64
            } else {
                let u = Philox4x32::sample_open01_f64(key, i as u64);
                let g = -(-u.ln()).ln();
                (l as f64) * inv_t + g
            }
        })
        .collect()
}
