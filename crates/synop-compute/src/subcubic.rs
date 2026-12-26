//! SubCubic-LLM (`arXiv:2612.40290`) — Strassen-Winograd 1/2-Level Recursion, Low-Precision
//! Error Control (Energy-Balanced Quadrant Permutation + BF16 Output Preservation), Frozen
//! Weight Input-Sum Precomputation, and Column-Interleaved SwiGLU Epilogue Fusion.
//!
//! Built cleanly atop SynOP's native CuTe layout algebra ([`crate::cute`]) and composable
//! Prologue/Epilogue Visitor Tree ([`crate::evt`]) with zero external dependencies.

use synop_dtype::ScalarDType;
use synop_hal::GpuArchProfile;

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::cute::{MainloopSchedule, SwizzleAtom};
use crate::evt::{evt_matmul, EpilogueNode, PrologueVisitor};
use crate::kernels::{subcubic_cpu, subcubic_cuda};
use crate::ops::matmul;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Strassen-Winograd recursion depth for SubCubic-LLM GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubCubicRecursion {
    /// Standard cubic GEMM (`1` matmul, FLOP ratio `1.0`).
    Cubic,
    /// 1-level Strassen-Winograd (`7` sub-GEMMs, `12.5%` FLOP reduction, `1 × K1 + 6 × K4`).
    SwLevel1,
    /// 2-level Strassen-Winograd (`49` sub-GEMMs, `23.4375%` FLOP reduction).
    SwLevel2,
}

impl SubCubicRecursion {
    /// Theoretical multiply-add FLOP ratio relative to standard cubic GEMM (`M*N*K`).
    #[inline]
    pub const fn theoretical_flop_ratio(self) -> f64 {
        match self {
            Self::Cubic => 1.0,
            Self::SwLevel1 => 7.0 / 8.0,
            Self::SwLevel2 => 49.0 / 64.0,
        }
    }

    /// Number of leaf sub-GEMMs executed at this recursion level.
    #[inline]
    pub const fn sub_gemm_count(self) -> usize {
        match self {
            Self::Cubic => 1,
            Self::SwLevel1 => 7,
            Self::SwLevel2 => 49,
        }
    }

    /// Kernel launch schedule `(k1_launches, k4_launches)`.
    ///
    /// - `Cubic`: `(0, 0)`
    /// - `SwLevel1`: `(1, 6)` (`1 × K1 + 6 × K4`)
    /// - `SwLevel2`: `(8, 48)` (outer + 7 inner levels)
    #[inline]
    pub const fn kernel_schedule(self) -> (usize, usize) {
        match self {
            Self::Cubic => (0, 0),
            Self::SwLevel1 => (1, 6),
            Self::SwLevel2 => (8, 48),
        }
    }
}

/// Precision & output-preservation policy for SubCubic-LLM sub-GEMMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubCubicPrecisionMode {
    /// Full IEEE FP32 inputs, FP32 accumulation, FP32 output.
    Fp32,
    /// BF16 inputs, FP32 accumulation, BF16-rounded output.
    Bf16,
    /// FP8 E4M3FN sub-GEMM inputs with FP32 accumulation and BF16 output preservation
    /// (SubCubic-LLM avoids requantizing to FP8 across Strassen output sums).
    Fp8E4m3Bf16Out,
    /// OCP FP4 E2M1 block-16 microscaled inputs with FP32 accumulation and BF16 output preservation.
    Fp4E2m1Bf16Out,
}

impl SubCubicPrecisionMode {
    /// Returns `true` when outputs are rounded to IEEE BF16 for error-bounded preservation.
    #[inline]
    pub const fn preserves_bf16_output(self) -> bool {
        matches!(
            self,
            Self::Bf16 | Self::Fp8E4m3Bf16Out | Self::Fp4E2m1Bf16Out
        )
    }

    #[inline]
    pub(crate) const fn cuda_mode_code(self) -> u64 {
        match self {
            Self::Fp32 => 0,
            Self::Bf16 => 1,
            Self::Fp8E4m3Bf16Out => 2,
            Self::Fp4E2m1Bf16Out => 3,
        }
    }
}

/// Execution configuration for SubCubic-LLM GEMM and fused SwiGLU operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubCubicConfig {
    /// Explicit recursion override; `None` auto-selects via [`SubCubicPlan::select`].
    pub recursion: Option<SubCubicRecursion>,
    /// Low-precision arithmetic and BF16 output preservation mode.
    pub precision: SubCubicPrecisionMode,
    /// Enables deterministic energy-balanced quadrant permutation to prevent low-precision
    /// cancellation swamping across outlier rows/columns.
    pub enable_permutation: bool,
    /// Minimum dimension threshold below which auto-selection falls back to `Cubic`.
    pub cubic_cutoff_min_dim: usize,
    /// Minimum dimension threshold at or above which auto-selection chooses `SwLevel2`.
    pub sw2_min_dim: usize,
    /// Deterministic PRNG seed for tie-breaking and data-oblivious permutation schedules.
    pub seed: u64,
}

impl Default for SubCubicConfig {
    fn default() -> Self {
        Self {
            recursion: None,
            precision: SubCubicPrecisionMode::Fp32,
            enable_permutation: false,
            cubic_cutoff_min_dim: 256,
            sw2_min_dim: 2048,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }
}

impl SubCubicConfig {
    /// 1-level Strassen-Winograd in FP32.
    pub const fn sw1_f32() -> Self {
        Self {
            recursion: Some(SubCubicRecursion::SwLevel1),
            precision: SubCubicPrecisionMode::Fp32,
            enable_permutation: false,
            cubic_cutoff_min_dim: 2,
            sw2_min_dim: 2048,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }

    /// 2-level Strassen-Winograd in FP32.
    pub const fn sw2_f32() -> Self {
        Self {
            recursion: Some(SubCubicRecursion::SwLevel2),
            precision: SubCubicPrecisionMode::Fp32,
            enable_permutation: false,
            cubic_cutoff_min_dim: 2,
            sw2_min_dim: 4,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }

    /// 1-level Strassen-Winograd in BF16 with energy-balanced permutation enabled.
    pub const fn sw1_bf16() -> Self {
        Self {
            recursion: Some(SubCubicRecursion::SwLevel1),
            precision: SubCubicPrecisionMode::Bf16,
            enable_permutation: true,
            cubic_cutoff_min_dim: 2,
            sw2_min_dim: 2048,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }

    /// 1-level Strassen-Winograd in FP8 E4M3FN with BF16 output preservation & balanced permutation.
    pub const fn sw1_fp8_bf16_out() -> Self {
        Self {
            recursion: Some(SubCubicRecursion::SwLevel1),
            precision: SubCubicPrecisionMode::Fp8E4m3Bf16Out,
            enable_permutation: true,
            cubic_cutoff_min_dim: 2,
            sw2_min_dim: 2048,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }

    /// 1-level Strassen-Winograd in FP4 E2M1 with BF16 output preservation & balanced permutation.
    pub const fn sw1_fp4_bf16_out() -> Self {
        Self {
            recursion: Some(SubCubicRecursion::SwLevel1),
            precision: SubCubicPrecisionMode::Fp4E2m1Bf16Out,
            enable_permutation: true,
            cubic_cutoff_min_dim: 2,
            sw2_min_dim: 2048,
            seed: 0x517C_C1B7_2722_0A95,
        }
    }
}

/// Execution plan selected for a `(M, N, K)` GEMM problem.
#[derive(Debug, Clone, PartialEq)]
pub struct SubCubicPlan {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub recursion: SubCubicRecursion,
    pub theoretical_flop_ratio: f64,
    pub sub_gemm_count: usize,
    pub k1_count: usize,
    pub k4_count: usize,
    pub mainloop_schedule: MainloopSchedule,
    pub precision: SubCubicPrecisionMode,
    pub enable_permutation: bool,
}

impl SubCubicPlan {
    /// Selects the Strassen-Winograd recursion level, theoretical FLOP ratio, `K1`/`K4`
    /// kernel schedule, and [`MainloopSchedule`] for dimensions `(m, n, k)`.
    pub fn select(m: usize, n: usize, k: usize, cfg: &SubCubicConfig) -> ComputeResult<Self> {
        Self::select_for_profile(m, n, k, cfg, GpuArchProfile::cpu_default())
    }

    /// Hardware-aware variant of [`Self::select`] using an explicit [`GpuArchProfile`].
    pub fn select_for_profile(
        m: usize,
        n: usize,
        k: usize,
        cfg: &SubCubicConfig,
        profile: GpuArchProfile,
    ) -> ComputeResult<Self> {
        if m == 0 || n == 0 || k == 0 {
            return Err(ComputeError::InvalidArgument(
                "SubCubicPlan::select requires m >= 1, n >= 1, k >= 1",
            ));
        }
        let min_dim = m.min(n).min(k);
        let recursion = match cfg.recursion {
            Some(explicit) => explicit,
            None => {
                if cfg.sw2_min_dim >= 4 && min_dim >= cfg.sw2_min_dim {
                    SubCubicRecursion::SwLevel2
                } else if cfg.cubic_cutoff_min_dim >= 2 && min_dim >= cfg.cubic_cutoff_min_dim {
                    SubCubicRecursion::SwLevel1
                } else {
                    SubCubicRecursion::Cubic
                }
            }
        };
        let (k1_count, k4_count) = recursion.kernel_schedule();
        let mainloop_schedule = MainloopSchedule::for_gpu_profile(profile, false);
        Ok(Self {
            m,
            n,
            k,
            recursion,
            theoretical_flop_ratio: recursion.theoretical_flop_ratio(),
            sub_gemm_count: recursion.sub_gemm_count(),
            k1_count,
            k4_count,
            mainloop_schedule,
            precision: cfg.precision,
            enable_permutation: cfg.enable_permutation,
        })
    }
}

/// Deterministic energy-balanced quadrant permutation plan for low-precision error control.
///
/// By pairing rows/columns of matched magnitude at identical local coordinates across the two
/// quadrant halves (`0..half` and `half..dim`), SubCubic-LLM prevents heavy-tailed outlier
/// channels from swamping low-magnitude rows/columns inside Winograd input sums (`S0..S3`,
/// `T0..T3`), cutting low-precision BF16/FP8/FP4 cancellation error dramatically.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubCubicPermutationPlan {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    /// `A_perm[r, _] = A[row_perm[r], _]`.
    pub row_perm: Vec<usize>,
    /// `inv_row_perm[orig_r] = perm_r` so `C[orig_r, _] = C_perm[inv_row_perm[orig_r], _]`.
    pub inv_row_perm: Vec<usize>,
    /// Shared contraction-axis permutation applied to columns of `A` and rows of `B` (cancels in `A @ B`).
    pub k_perm: Vec<usize>,
    pub inv_k_perm: Vec<usize>,
    /// `B_perm[_, c] = B[_, col_perm[c]]`.
    pub col_perm: Vec<usize>,
    /// `inv_col_perm[orig_c] = perm_c` so `C[_, orig_c] = C_perm[_, inv_col_perm[orig_c]]`.
    pub inv_col_perm: Vec<usize>,
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn invert_perm(perm: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; perm.len()];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        inv[old_idx] = new_idx;
    }
    inv
}

/// Builds a deterministic energy-balanced permutation pairing matched-magnitude indices across
/// `(0..half)` and `(half..dim)` so `Q0` and `Q1` share identical magnitude profiles at every
/// local index.
fn build_energy_paired_perm(energies: &[f64], seed: u64) -> Vec<usize> {
    let dim = energies.len();
    if dim <= 1 {
        return (0..dim).collect();
    }
    let mut order: Vec<(usize, f64, u64)> = Vec::with_capacity(dim);
    let mut rng = seed ^ (dim as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    for (i, &e) in energies.iter().enumerate() {
        let tie = splitmix64(&mut rng);
        order.push((i, e, tie));
    }
    order.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let half = dim.div_ceil(2);
    let pairs = dim / 2;
    let mut perm = vec![0usize; dim];
    for p in 0..pairs {
        perm[p] = order[2 * p].0;
        perm[half + p] = order[2 * p + 1].0;
    }
    if dim % 2 == 1 {
        // Place the lowest-energy index in the last top slot (paired with zero padding in bottom).
        perm[half - 1] = order[dim - 1].0;
    }
    perm
}

/// Deterministic Fisher-Yates shuffle used when data-oblivious permutation is requested (`None`).
fn build_seeded_shuffle_perm(dim: usize, seed: u64) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..dim).collect();
    let mut rng = seed ^ (dim as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    for i in (1..dim).rev() {
        let j = (splitmix64(&mut rng) as usize) % (i + 1);
        perm.swap(i, j);
    }
    perm
}

impl SubCubicPermutationPlan {
    /// Identity (no-op) permutation plan for `(m, k, n)`.
    pub fn identity(m: usize, k: usize, n: usize) -> ComputeResult<Self> {
        if m == 0 || k == 0 || n == 0 {
            return Err(ComputeError::InvalidArgument(
                "SubCubicPermutationPlan requires m >= 1, k >= 1, n >= 1",
            ));
        }
        let row_perm: Vec<usize> = (0..m).collect();
        let k_perm: Vec<usize> = (0..k).collect();
        let col_perm: Vec<usize> = (0..n).collect();
        Ok(Self {
            m,
            k,
            n,
            inv_row_perm: row_perm.clone(),
            row_perm,
            inv_k_perm: k_perm.clone(),
            k_perm,
            inv_col_perm: col_perm.clone(),
            col_perm,
        })
    }

    /// Builds a deterministic energy-balanced quadrant permutation plan from optional host slices
    /// `a_f32_opt: [M, K]` and `b_f32_opt: [K, N]` (falling back to seeded bijective shuffles
    /// along any axis whose energy profile is not supplied).
    pub fn build_balanced(
        a_f32_opt: Option<&[f32]>,
        b_f32_opt: Option<&[f32]>,
        m: usize,
        k: usize,
        n: usize,
        seed: u64,
    ) -> ComputeResult<Self> {
        if m == 0 || k == 0 || n == 0 {
            return Err(ComputeError::InvalidArgument(
                "SubCubicPermutationPlan::build_balanced requires m >= 1, k >= 1, n >= 1",
            ));
        }
        if let Some(a) = a_f32_opt {
            if a.len() != m * k {
                return Err(ComputeError::InvalidArgument(
                    "SubCubicPermutationPlan::build_balanced A slice length != M * K",
                ));
            }
        }
        if let Some(b) = b_f32_opt {
            if b.len() != k * n {
                return Err(ComputeError::InvalidArgument(
                    "SubCubicPermutationPlan::build_balanced B slice length != K * N",
                ));
            }
        }

        let row_perm = match a_f32_opt {
            Some(a) => {
                let mut row_e = vec![0.0f64; m];
                for (r, slot) in row_e.iter_mut().enumerate().take(m) {
                    let row = &a[r * k..(r + 1) * k];
                    let mut amax = 0.0f64;
                    let mut sum_sq = 0.0f64;
                    for &v in row {
                        let av = (v as f64).abs();
                        if av > amax {
                            amax = av;
                        }
                        sum_sq += av * av;
                    }
                    *slot = amax + (sum_sq / (k as f64)).sqrt();
                }
                build_energy_paired_perm(&row_e, seed ^ 0xA11A)
            }
            None => build_seeded_shuffle_perm(m, seed ^ 0xA11A),
        };

        let k_perm = match (a_f32_opt, b_f32_opt) {
            (None, None) => build_seeded_shuffle_perm(k, seed ^ 0xB22B),
            (a_opt, b_opt) => {
                let mut k_e = vec![0.0f64; k];
                if let Some(a) = a_opt {
                    for r in 0..m {
                        let row = &a[r * k..(r + 1) * k];
                        for (c, &v) in row.iter().enumerate() {
                            let av = (v as f64).abs();
                            if av > k_e[c] {
                                k_e[c] = av;
                            }
                        }
                    }
                }
                if let Some(b) = b_opt {
                    for (r, slot) in k_e.iter_mut().enumerate().take(k) {
                        let row = &b[r * n..(r + 1) * n];
                        let mut amax = 0.0f64;
                        for &v in row {
                            let av = (v as f64).abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        *slot += amax;
                    }
                }
                build_energy_paired_perm(&k_e, seed ^ 0xB22B)
            }
        };

        let col_perm = match b_f32_opt {
            Some(b) => {
                let mut col_amax = vec![0.0f64; n];
                let mut col_sq = vec![0.0f64; n];
                for r in 0..k {
                    let row = &b[r * n..(r + 1) * n];
                    for c in 0..n {
                        let av = (row[c] as f64).abs();
                        if av > col_amax[c] {
                            col_amax[c] = av;
                        }
                        col_sq[c] += av * av;
                    }
                }
                let col_e: Vec<f64> = (0..n)
                    .map(|c| col_amax[c] + (col_sq[c] / (k as f64)).sqrt())
                    .collect();
                build_energy_paired_perm(&col_e, seed ^ 0xC33C)
            }
            None => build_seeded_shuffle_perm(n, seed ^ 0xC33C),
        };

        let inv_row_perm = invert_perm(&row_perm);
        let inv_k_perm = invert_perm(&k_perm);
        let inv_col_perm = invert_perm(&col_perm);

        Ok(Self {
            m,
            k,
            n,
            row_perm,
            inv_row_perm,
            k_perm,
            inv_k_perm,
            col_perm,
            inv_col_perm,
        })
    }

    /// Builds an energy-balanced permutation plan specifically preserving adjacent `(up, gate)`
    /// column pairs `[2*j, 2*j + 1]` for SwiGLU column-interleaved weights `[K, 2*D_ff]`.
    fn build_balanced_swiglu_pairs(
        x_f32: &[f32],
        w_interleaved_f32: &[f32],
        m: usize,
        k: usize,
        d_ff: usize,
        seed: u64,
    ) -> ComputeResult<(Self, Vec<usize>, Vec<usize>)> {
        let n = 2 * d_ff;
        let base = Self::build_balanced(Some(x_f32), Some(w_interleaved_f32), m, k, n, seed)?;

        let mut pair_e = vec![0.0f64; d_ff];
        for r in 0..k {
            let row = &w_interleaved_f32[r * n..(r + 1) * n];
            for j in 0..d_ff {
                let e = (row[2 * j] as f64).abs().max((row[2 * j + 1] as f64).abs());
                if e > pair_e[j] {
                    pair_e[j] = e;
                }
            }
        }
        let pair_perm = build_energy_paired_perm(&pair_e, seed ^ 0xD44D);
        let inv_pair_perm = invert_perm(&pair_perm);

        let mut col_perm = Vec::with_capacity(n);
        for &orig_j in &pair_perm {
            col_perm.push(2 * orig_j);
            col_perm.push(2 * orig_j + 1);
        }
        let inv_col_perm = invert_perm(&col_perm);

        let plan = Self {
            m,
            k,
            n,
            row_perm: base.row_perm,
            inv_row_perm: base.inv_row_perm,
            k_perm: base.k_perm,
            inv_k_perm: base.inv_k_perm,
            col_perm,
            inv_col_perm,
        };
        Ok((plan, pair_perm, inv_pair_perm))
    }
}

/// Precomputed Winograd weight quadrants & input sums (`B00, B10, B11, T0, T1, T2, T3`)
/// for frozen inference / LoRA weights, eliminating all runtime weight-side sum traffic.
#[derive(Clone)]
pub struct PrecomputedWeightInputSums {
    pub k: usize,
    pub n: usize,
    pub half_k: usize,
    pub half_n: usize,
    pub precision: SubCubicPrecisionMode,
    pub b00: DenseTensor,
    pub b10: DenseTensor,
    pub b11: DenseTensor,
    pub t0: DenseTensor,
    pub t1: DenseTensor,
    pub t2: DenseTensor,
    pub t3: DenseTensor,
    pub k_perm: Option<Vec<usize>>,
    pub col_perm: Option<Vec<usize>>,
    pub inv_col_perm: Option<Vec<usize>>,
}

impl PrecomputedWeightInputSums {
    /// Precomputes and stores the 7 Winograd weight operands `(B00, B10, B11, T0..T3)` on `ctx`.
    pub fn precompute(
        ctx: &ComputeContext,
        w: &DenseTensor,
        precision: SubCubicPrecisionMode,
        perm: Option<&SubCubicPermutationPlan>,
    ) -> ComputeResult<Self> {
        ensure_contiguous!(ctx, w);
        if w.rank() != 2 || !w.is_dense() || !matches!(w.dtype(), ScalarDType::F32 | ScalarDType::BF16)
        {
            return Err(ComputeError::InvalidArgument(
                "PrecomputedWeightInputSums::precompute requires dense 2D F32/BF16 weight [K, N]",
            ));
        }
        let k = w.dims()[0];
        let n = w.dims()[1];
        if k == 0 || n == 0 {
            return Err(ComputeError::InvalidArgument(
                "PrecomputedWeightInputSums::precompute requires non-empty weight dimensions",
            ));
        }
        if let Some(p) = perm {
            if p.k != k || p.n != n {
                return Err(ComputeError::InvalidArgument(
                    "PrecomputedWeightInputSums permutation dimensions do not match weight [K, N]",
                ));
            }
        }

        let half_k = k.div_ceil(2);
        let half_n = n.div_ceil(2);
        let k_perm = perm.map(|p| p.k_perm.clone());
        let col_perm = perm.map(|p| p.col_perm.clone());
        let inv_col_perm = perm.map(|p| p.inv_col_perm.clone());

        let [b00, b10, b11, t0, t1, t2, t3] = build_w_input_sums_tensors(
            ctx,
            w,
            half_k,
            half_n,
            k_perm.as_deref(),
            col_perm.as_deref(),
            precision,
        )?;

        Ok(Self {
            k,
            n,
            half_k,
            half_n,
            precision,
            b00,
            b10,
            b11,
            t0,
            t1,
            t2,
            t3,
            k_perm,
            col_perm,
            inv_col_perm,
        })
    }

    /// Total device/host byte footprint of all 7 cached Winograd weight tensors + permutation maps.
    pub fn memory_bytes(&self) -> usize {
        let tensor_bytes = self.b00.byte_len()
            + self.b10.byte_len()
            + self.b11.byte_len()
            + self.t0.byte_len()
            + self.t1.byte_len()
            + self.t2.byte_len()
            + self.t3.byte_len();
        let perm_elems = self.k_perm.as_ref().map_or(0, Vec::len)
            + self.col_perm.as_ref().map_or(0, Vec::len)
            + self.inv_col_perm.as_ref().map_or(0, Vec::len);
        tensor_bytes + perm_elems * core::mem::size_of::<usize>()
    }
}

fn validate_2d_f32_or_bf16(t: &DenseTensor, msg: &'static str) -> ComputeResult<(usize, usize)> {
    if t.rank() != 2 || !t.is_dense() || !matches!(t.dtype(), ScalarDType::F32 | ScalarDType::BF16) {
        return Err(ComputeError::InvalidArgument(msg));
    }
    let (r, c) = (t.dims()[0], t.dims()[1]);
    if r == 0 || c == 0 {
        return Err(ComputeError::InvalidArgument(msg));
    }
    Ok((r, c))
}

fn upload_u32_perm(ctx: &ComputeContext, perm: &[usize]) -> ComputeResult<DenseTensor> {
    let data: Vec<u32> = perm.iter().map(|&v| v as u32).collect();
    DenseTensor::from_u32_slice(ctx, &[data.len() as i64], &data)
}

fn build_a_input_sums_tensors(
    ctx: &ComputeContext,
    a: &DenseTensor,
    half_m: usize,
    half_k: usize,
    row_perm: Option<&[usize]>,
    k_perm: Option<&[usize]>,
    precision: SubCubicPrecisionMode,
) -> ComputeResult<[DenseTensor; 7]> {
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let shape = [half_m as i64, half_k as i64];

    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && a.dtype() == ScalarDType::F32
        && matches!(precision, SubCubicPrecisionMode::Fp32 | SubCubicPrecisionMode::Bf16)
    {
        let mut a00 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut a01 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut a11 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut s0 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut s1 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut s2 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut s3 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let rp_t = row_perm.map(|p| upload_u32_perm(ctx, p)).transpose()?;
        let kp_t = k_perm.map(|p| upload_u32_perm(ctx, p)).transpose()?;
        subcubic_cuda::cuda_subcubic_k1_input_sums_f32(
            ctx,
            a,
            rp_t.as_ref(),
            kp_t.as_ref(),
            &mut a00,
            &mut a01,
            &mut a11,
            &mut s0,
            &mut s1,
            &mut s2,
            &mut s3,
            m,
            k,
            half_m,
            half_k,
            precision.cuda_mode_code(),
            1.0,
        )?;
        return Ok([a00, a01, a11, s0, s1, s2, s3]);
    }

    let a_vec = a.to_f32_vec(ctx)?;
    let [a00, a01, a11, s0, s1, s2, s3] = subcubic_cpu::cpu_subcubic_k1_input_sums_slice(
        &a_vec, m, k, half_m, half_k, row_perm, k_perm, precision,
    );
    Ok([
        DenseTensor::from_f32_slice(ctx, &shape, &a00)?,
        DenseTensor::from_f32_slice(ctx, &shape, &a01)?,
        DenseTensor::from_f32_slice(ctx, &shape, &a11)?,
        DenseTensor::from_f32_slice(ctx, &shape, &s0)?,
        DenseTensor::from_f32_slice(ctx, &shape, &s1)?,
        DenseTensor::from_f32_slice(ctx, &shape, &s2)?,
        DenseTensor::from_f32_slice(ctx, &shape, &s3)?,
    ])
}

fn build_w_input_sums_tensors(
    ctx: &ComputeContext,
    b: &DenseTensor,
    half_k: usize,
    half_n: usize,
    k_perm: Option<&[usize]>,
    col_perm: Option<&[usize]>,
    precision: SubCubicPrecisionMode,
) -> ComputeResult<[DenseTensor; 7]> {
    let (k, n) = (b.dims()[0], b.dims()[1]);
    let shape = [half_k as i64, half_n as i64];

    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && b.dtype() == ScalarDType::F32
        && matches!(precision, SubCubicPrecisionMode::Fp32 | SubCubicPrecisionMode::Bf16)
    {
        let mut b00 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut b10 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut b11 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut t0 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut t1 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut t2 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let mut t3 = DenseTensor::allocate(ctx, &shape, ScalarDType::F32)?;
        let kp_t = k_perm.map(|p| upload_u32_perm(ctx, p)).transpose()?;
        let cp_t = col_perm.map(|p| upload_u32_perm(ctx, p)).transpose()?;
        subcubic_cuda::cuda_subcubic_w_input_sums_f32(
            ctx,
            b,
            kp_t.as_ref(),
            cp_t.as_ref(),
            &mut b00,
            &mut b10,
            &mut b11,
            &mut t0,
            &mut t1,
            &mut t2,
            &mut t3,
            k,
            n,
            half_k,
            half_n,
            precision.cuda_mode_code(),
            1.0,
        )?;
        return Ok([b00, b10, b11, t0, t1, t2, t3]);
    }

    let b_vec = b.to_f32_vec(ctx)?;
    let [b00, b10, b11, t0, t1, t2, t3] = subcubic_cpu::cpu_subcubic_w_input_sums_slice(
        &b_vec, k, n, half_k, half_n, k_perm, col_perm, precision,
    );
    Ok([
        DenseTensor::from_f32_slice(ctx, &shape, &b00)?,
        DenseTensor::from_f32_slice(ctx, &shape, &b10)?,
        DenseTensor::from_f32_slice(ctx, &shape, &b11)?,
        DenseTensor::from_f32_slice(ctx, &shape, &t0)?,
        DenseTensor::from_f32_slice(ctx, &shape, &t1)?,
        DenseTensor::from_f32_slice(ctx, &shape, &t2)?,
        DenseTensor::from_f32_slice(ctx, &shape, &t3)?,
    ])
}

#[allow(clippy::too_many_arguments)]
fn combine_k4_output_tensor(
    ctx: &ComputeContext,
    m_prods: &[DenseTensor; 7],
    m: usize,
    n: usize,
    half_m: usize,
    half_n: usize,
    row_perm: Option<&[usize]>,
    inv_row_perm: Option<&[usize]>,
    col_perm: Option<&[usize]>,
    inv_col_perm: Option<&[usize]>,
    round_bf16: bool,
    swiglu_interleaved: bool,
) -> ComputeResult<DenseTensor> {
    let out_n = if swiglu_interleaved { n / 2 } else { n };
    let mut out = DenseTensor::allocate(ctx, &[m as i64, out_n as i64], ScalarDType::F32)?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let rp_t = row_perm.map(|p| upload_u32_perm(ctx, p)).transpose()?;
            let cp_t = col_perm.map(|p| upload_u32_perm(ctx, p)).transpose()?;
            let refs = [
                &m_prods[0],
                &m_prods[1],
                &m_prods[2],
                &m_prods[3],
                &m_prods[4],
                &m_prods[5],
                &m_prods[6],
            ];
            subcubic_cuda::cuda_subcubic_k4_output_combine_evt_f32(
                ctx,
                refs,
                rp_t.as_ref(),
                cp_t.as_ref(),
                &mut out,
                m,
                n,
                half_m,
                half_n,
                0,
                round_bf16,
                swiglu_interleaved,
                SwizzleAtom::smem_bank_conflict_free_f32(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            let m0 = m_prods[0].to_f32_vec(ctx)?;
            let m1 = m_prods[1].to_f32_vec(ctx)?;
            let m2 = m_prods[2].to_f32_vec(ctx)?;
            let m3 = m_prods[3].to_f32_vec(ctx)?;
            let m4 = m_prods[4].to_f32_vec(ctx)?;
            let m5 = m_prods[5].to_f32_vec(ctx)?;
            let m6 = m_prods[6].to_f32_vec(ctx)?;
            let refs: [&[f32]; 7] = [&m0, &m1, &m2, &m3, &m4, &m5, &m6];
            let out_s = out.as_host_f32_mut()?;
            subcubic_cpu::cpu_subcubic_k4_output_combine(
                ctx.require_cpu_device()?,
                refs,
                m,
                n,
                half_m,
                half_n,
                inv_row_perm,
                inv_col_perm,
                round_bf16,
                swiglu_interleaved,
                out_s,
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let m0 = m_prods[0].to_f32_vec(ctx)?;
            let m1 = m_prods[1].to_f32_vec(ctx)?;
            let m2 = m_prods[2].to_f32_vec(ctx)?;
            let m3 = m_prods[3].to_f32_vec(ctx)?;
            let m4 = m_prods[4].to_f32_vec(ctx)?;
            let m5 = m_prods[5].to_f32_vec(ctx)?;
            let m6 = m_prods[6].to_f32_vec(ctx)?;
            let refs: [&[f32]; 7] = [&m0, &m1, &m2, &m3, &m4, &m5, &m6];
            let mut host_out = vec![0.0f32; m * out_n];
            subcubic_cpu::cpu_subcubic_k4_output_combine(
                cpu.require_cpu_device()?,
                refs,
                m,
                n,
                half_m,
                half_n,
                inv_row_perm,
                inv_col_perm,
                round_bf16,
                swiglu_interleaved,
                &mut host_out,
            )?;
            DenseTensor::from_f32_slice(ctx, &[m as i64, out_n as i64], &host_out)
        }
    }
}

fn subcubic_level1_raw(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    precision: SubCubicPrecisionMode,
    round_output_bf16: bool,
) -> ComputeResult<DenseTensor> {
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let n = b.dims()[1];
    let half_m = m.div_ceil(2);
    let half_k = k.div_ceil(2);
    let half_n = n.div_ceil(2);

    let [a00, a01, a11, s0, s1, s2, s3] =
        build_a_input_sums_tensors(ctx, a, half_m, half_k, None, None, precision)?;
    let [b00, b10, b11, t0, t1, t2, t3] =
        build_w_input_sums_tensors(ctx, b, half_k, half_n, None, None, precision)?;

    let m0 = matmul(ctx, &a00, &b00, false)?;
    let m1 = matmul(ctx, &a01, &b10, false)?;
    let m2 = matmul(ctx, &s0, &t0, false)?;
    let m3 = matmul(ctx, &s1, &t1, false)?;
    let m4 = matmul(ctx, &s2, &t2, false)?;
    let m5 = matmul(ctx, &s3, &b11, false)?;
    let m6 = matmul(ctx, &a11, &t3, false)?;

    combine_k4_output_tensor(
        ctx,
        &[m0, m1, m2, m3, m4, m5, m6],
        m,
        n,
        half_m,
        half_n,
        None,
        None,
        None,
        None,
        round_output_bf16,
        false,
    )
}

fn subcubic_cubic_precision(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    precision: SubCubicPrecisionMode,
) -> ComputeResult<DenseTensor> {
    if precision == SubCubicPrecisionMode::Fp32 && a.dtype() == ScalarDType::F32 && b.dtype() == ScalarDType::F32 {
        return matmul(ctx, a, b, false);
    }
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let n = b.dims()[1];
    let mut av = a.to_f32_vec(ctx)?;
    let mut bv = b.to_f32_vec(ctx)?;
    subcubic_cpu::quantize_submatrix_inplace(&mut av, m, k, precision, true);
    subcubic_cpu::quantize_submatrix_inplace(&mut bv, k, n, precision, false);
    let aq = DenseTensor::from_f32_slice(ctx, &[m as i64, k as i64], &av)?;
    let bq = DenseTensor::from_f32_slice(ctx, &[k as i64, n as i64], &bv)?;
    if precision.preserves_bf16_output() {
        evt_matmul(
            ctx,
            &aq,
            &bq,
            false,
            &[],
            &PrologueVisitor::Identity,
            &EpilogueNode::round_bf16(EpilogueNode::accum()),
        )
    } else {
        matmul(ctx, &aq, &bq, false)
    }
}

/// Executes SubCubic-LLM (`arXiv:2612.40290`) Matrix Multiplication `C = A @ B` using
/// Strassen-Winograd 1/2-level recursion, optional energy-balanced quadrant permutation,
/// and low-precision BF16/FP8/FP4 quantization with BF16 output preservation.
pub fn subcubic_matmul(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    cfg: &SubCubicConfig,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, a, b);
    let (m, k) = validate_2d_f32_or_bf16(
        a,
        "subcubic_matmul requires dense 2D F32/BF16 input A [M, K]",
    )?;
    let (bk, n) = validate_2d_f32_or_bf16(
        b,
        "subcubic_matmul requires dense 2D F32/BF16 input B [K, N]",
    )?;
    if bk != k {
        return Err(ComputeError::InvalidArgument(
            "subcubic_matmul K dimension mismatch between A and B",
        ));
    }

    let profile = ctx.device().capabilities().arch_profile();
    let plan = SubCubicPlan::select_for_profile(m, n, k, cfg, profile)?;

    if plan.recursion == SubCubicRecursion::Cubic {
        return subcubic_cubic_precision(ctx, a, b, cfg.precision);
    }

    let perm_opt = if cfg.enable_permutation {
        let av = a.to_f32_vec(ctx)?;
        let bv = b.to_f32_vec(ctx)?;
        Some(SubCubicPermutationPlan::build_balanced(
            Some(&av),
            Some(&bv),
            m,
            k,
            n,
            cfg.seed,
        )?)
    } else {
        None
    };

    let half_m = m.div_ceil(2);
    let half_k = k.div_ceil(2);
    let half_n = n.div_ceil(2);
    let outer_prec = match plan.recursion {
        SubCubicRecursion::SwLevel1 => cfg.precision,
        // For Level-2, quantize at the leaf sub-GEMMs so inner sums stay crisp before leaf quant
        SubCubicRecursion::SwLevel2 => SubCubicPrecisionMode::Fp32,
        SubCubicRecursion::Cubic => unreachable!(),
    };

    let [a00, a01, a11, s0, s1, s2, s3] = build_a_input_sums_tensors(
        ctx,
        a,
        half_m,
        half_k,
        perm_opt.as_ref().map(|p| p.row_perm.as_slice()),
        perm_opt.as_ref().map(|p| p.k_perm.as_slice()),
        outer_prec,
    )?;
    let [b00, b10, b11, t0, t1, t2, t3] = build_w_input_sums_tensors(
        ctx,
        b,
        half_k,
        half_n,
        perm_opt.as_ref().map(|p| p.k_perm.as_slice()),
        perm_opt.as_ref().map(|p| p.col_perm.as_slice()),
        outer_prec,
    )?;

    let m_prods = match plan.recursion {
        SubCubicRecursion::SwLevel1 => [
            matmul(ctx, &a00, &b00, false)?,
            matmul(ctx, &a01, &b10, false)?,
            matmul(ctx, &s0, &t0, false)?,
            matmul(ctx, &s1, &t1, false)?,
            matmul(ctx, &s2, &t2, false)?,
            matmul(ctx, &s3, &b11, false)?,
            matmul(ctx, &a11, &t3, false)?,
        ],
        SubCubicRecursion::SwLevel2 => [
            subcubic_level1_raw(ctx, &a00, &b00, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &a01, &b10, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &s0, &t0, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &s1, &t1, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &s2, &t2, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &s3, &b11, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &a11, &t3, cfg.precision, false)?,
        ],
        SubCubicRecursion::Cubic => unreachable!(),
    };

    combine_k4_output_tensor(
        ctx,
        &m_prods,
        m,
        n,
        half_m,
        half_n,
        perm_opt.as_ref().map(|p| p.row_perm.as_slice()),
        perm_opt.as_ref().map(|p| p.inv_row_perm.as_slice()),
        perm_opt.as_ref().map(|p| p.col_perm.as_slice()),
        perm_opt.as_ref().map(|p| p.inv_col_perm.as_slice()),
        cfg.precision.preserves_bf16_output(),
        false,
    )
}

/// Executes SubCubic-LLM GEMM against [`PrecomputedWeightInputSums`] (`B00, B10, B11, T0..T3`),
/// computing ONLY the activation-side `K1` input sums (`S0..S3`) at runtime.
pub fn subcubic_matmul_with_cached_weights(
    ctx: &ComputeContext,
    a: &DenseTensor,
    cached_w: &PrecomputedWeightInputSums,
    cfg: &SubCubicConfig,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, a);
    let (m, k) = validate_2d_f32_or_bf16(
        a,
        "subcubic_matmul_with_cached_weights requires dense 2D F32/BF16 input A [M, K]",
    )?;
    if k != cached_w.k {
        return Err(ComputeError::InvalidArgument(
            "subcubic_matmul_with_cached_weights K dimension mismatch with PrecomputedWeightInputSums",
        ));
    }

    let profile = ctx.device().capabilities().arch_profile();
    let plan = SubCubicPlan::select_for_profile(m, cached_w.n, k, cfg, profile)?;
    let half_m = m.div_ceil(2);
    let half_k = cached_w.half_k;
    let half_n = cached_w.half_n;

    let (row_perm, inv_row_perm) = if cfg.enable_permutation {
        let av = a.to_f32_vec(ctx)?;
        let p = SubCubicPermutationPlan::build_balanced(Some(&av), None, m, k, cached_w.n, cfg.seed)?;
        (Some(p.row_perm), Some(p.inv_row_perm))
    } else {
        (None, None)
    };

    let [a00, a01, a11, s0, s1, s2, s3] = build_a_input_sums_tensors(
        ctx,
        a,
        half_m,
        half_k,
        row_perm.as_deref(),
        cached_w.k_perm.as_deref(),
        cached_w.precision,
    )?;

    let m_prods = match plan.recursion {
        SubCubicRecursion::SwLevel2 => [
            subcubic_level1_raw(ctx, &a00, &cached_w.b00, SubCubicPrecisionMode::Fp32, false)?,
            subcubic_level1_raw(ctx, &a01, &cached_w.b10, SubCubicPrecisionMode::Fp32, false)?,
            subcubic_level1_raw(ctx, &s0, &cached_w.t0, SubCubicPrecisionMode::Fp32, false)?,
            subcubic_level1_raw(ctx, &s1, &cached_w.t1, SubCubicPrecisionMode::Fp32, false)?,
            subcubic_level1_raw(ctx, &s2, &cached_w.t2, SubCubicPrecisionMode::Fp32, false)?,
            subcubic_level1_raw(ctx, &s3, &cached_w.b11, SubCubicPrecisionMode::Fp32, false)?,
            subcubic_level1_raw(ctx, &a11, &cached_w.t3, SubCubicPrecisionMode::Fp32, false)?,
        ],
        SubCubicRecursion::Cubic | SubCubicRecursion::SwLevel1 => [
            matmul(ctx, &a00, &cached_w.b00, false)?,
            matmul(ctx, &a01, &cached_w.b10, false)?,
            matmul(ctx, &s0, &cached_w.t0, false)?,
            matmul(ctx, &s1, &cached_w.t1, false)?,
            matmul(ctx, &s2, &cached_w.t2, false)?,
            matmul(ctx, &s3, &cached_w.b11, false)?,
            matmul(ctx, &a11, &cached_w.t3, false)?,
        ],
    };

    combine_k4_output_tensor(
        ctx,
        &m_prods,
        m,
        cached_w.n,
        half_m,
        half_n,
        row_perm.as_deref(),
        inv_row_perm.as_deref(),
        cached_w.col_perm.as_deref(),
        cached_w.inv_col_perm.as_deref(),
        cached_w.precision.preserves_bf16_output() || cfg.precision.preserves_bf16_output(),
        false,
    )
}

/// Packs `w_up: [K, D_ff]` and `w_gate: [K, D_ff]` into column-interleaved `[K, 2*D_ff]`
/// (`col 2j = w_up[:, j]`, `col 2j+1 = w_gate[:, j]`) so the final SubCubic-LLM `K4` EVT
/// computes `silu(gate) * up` simultaneously per output tile without materializing `[M, 2*D_ff]`.
pub fn pack_swiglu_interleaved_weights(
    ctx: &ComputeContext,
    w_up: &DenseTensor,
    w_gate: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, w_up, w_gate);
    let (k, d_ff) = validate_2d_f32_or_bf16(
        w_up,
        "pack_swiglu_interleaved_weights requires dense 2D F32/BF16 w_up [K, D_ff]",
    )?;
    let (kg, dg) = validate_2d_f32_or_bf16(
        w_gate,
        "pack_swiglu_interleaved_weights requires dense 2D F32/BF16 w_gate [K, D_ff]",
    )?;
    if k != kg || d_ff != dg {
        return Err(ComputeError::InvalidArgument(
            "pack_swiglu_interleaved_weights w_up and w_gate shape mismatch",
        ));
    }

    let up_v = w_up.to_f32_vec(ctx)?;
    let gate_v = w_gate.to_f32_vec(ctx)?;
    let mut out_v = vec![0.0f32; k * (2 * d_ff)];

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            subcubic_cpu::cpu_pack_swiglu_interleaved(
                ctx.require_cpu_device()?,
                &up_v,
                &gate_v,
                k,
                d_ff,
                &mut out_v,
            )?;
        }
        DomainDispatchMode::NativeCuda | DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            subcubic_cpu::cpu_pack_swiglu_interleaved(
                cpu.require_cpu_device()?,
                &up_v,
                &gate_v,
                k,
                d_ff,
                &mut out_v,
            )?;
        }
    }

    DenseTensor::from_f32_slice(ctx, &[k as i64, (2 * d_ff) as i64], &out_v)
}

/// Runs SubCubic-LLM (`K1 + 6 × K4`) with column-interleaved `EpilogueNode::SwiGluInterleaved`
/// fused directly at the output quadrants so `[M, 2*D_ff]` is NEVER materialized in HBM.
///
/// - `x`: `[M, K]`
/// - `w_up_gate_interleaved`: `[K, 2*D_ff]` created via [`pack_swiglu_interleaved_weights`]
/// - Returns `[M, D_ff]` where `out[i, j] = silu((x @ w_gate)[i, j]) * (x @ w_up)[i, j]`.
pub fn subcubic_matmul_swiglu_fused(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_up_gate_interleaved: &DenseTensor,
    cfg: &SubCubicConfig,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x, w_up_gate_interleaved);
    let (m, k) = validate_2d_f32_or_bf16(
        x,
        "subcubic_matmul_swiglu_fused requires dense 2D F32/BF16 input x [M, K]",
    )?;
    let (wk, n) = validate_2d_f32_or_bf16(
        w_up_gate_interleaved,
        "subcubic_matmul_swiglu_fused requires dense 2D F32/BF16 interleaved weights [K, 2*D_ff]",
    )?;
    if wk != k || n < 2 || n % 2 != 0 {
        return Err(ComputeError::InvalidArgument(
            "subcubic_matmul_swiglu_fused requires w shape [K, 2*D_ff] with even 2*D_ff >= 2",
        ));
    }
    let d_ff = n / 2;

    let profile = ctx.device().capabilities().arch_profile();
    let plan = SubCubicPlan::select_for_profile(m, n, k, cfg, profile)?;

    if plan.recursion == SubCubicRecursion::Cubic {
        let mut epi = EpilogueNode::swiglu_interleaved(EpilogueNode::accum());
        if cfg.precision.preserves_bf16_output() {
            epi = EpilogueNode::round_bf16(epi);
        }
        if cfg.precision == SubCubicPrecisionMode::Fp32 {
            return evt_matmul(
                ctx,
                x,
                w_up_gate_interleaved,
                false,
                &[],
                &PrologueVisitor::Identity,
                &epi,
            );
        }
        let mut xv = x.to_f32_vec(ctx)?;
        let mut wv = w_up_gate_interleaved.to_f32_vec(ctx)?;
        subcubic_cpu::quantize_submatrix_inplace(&mut xv, m, k, cfg.precision, true);
        subcubic_cpu::quantize_submatrix_inplace(&mut wv, k, n, cfg.precision, false);
        let xq = DenseTensor::from_f32_slice(ctx, &[m as i64, k as i64], &xv)?;
        let wq = DenseTensor::from_f32_slice(ctx, &[k as i64, n as i64], &wv)?;
        return evt_matmul(ctx, &xq, &wq, false, &[], &PrologueVisitor::Identity, &epi);
    }

    // Keep (up, gate) pairs atomic across the 2x2 column split even when D_ff is odd!
    let half_m = m.div_ceil(2);
    let half_k = k.div_ceil(2);
    let half_d_ff = d_ff.div_ceil(2);
    let half_n = 2 * half_d_ff;

    let (perm_opt, pair_perm_opt, inv_pair_perm_opt) = if cfg.enable_permutation {
        let xv = x.to_f32_vec(ctx)?;
        let wv = w_up_gate_interleaved.to_f32_vec(ctx)?;
        let (p, pp, ipp) = SubCubicPermutationPlan::build_balanced_swiglu_pairs(
            &xv, &wv, m, k, d_ff, cfg.seed,
        )?;
        (Some(p), Some(pp), Some(ipp))
    } else {
        (None, None, None)
    };

    let outer_prec = match plan.recursion {
        SubCubicRecursion::SwLevel1 => cfg.precision,
        SubCubicRecursion::SwLevel2 => SubCubicPrecisionMode::Fp32,
        SubCubicRecursion::Cubic => unreachable!(),
    };

    let [a00, a01, a11, s0, s1, s2, s3] = build_a_input_sums_tensors(
        ctx,
        x,
        half_m,
        half_k,
        perm_opt.as_ref().map(|p| p.row_perm.as_slice()),
        perm_opt.as_ref().map(|p| p.k_perm.as_slice()),
        outer_prec,
    )?;
    let [b00, b10, b11, t0, t1, t2, t3] = build_w_input_sums_tensors(
        ctx,
        w_up_gate_interleaved,
        half_k,
        half_n,
        perm_opt.as_ref().map(|p| p.k_perm.as_slice()),
        perm_opt.as_ref().map(|p| p.col_perm.as_slice()),
        outer_prec,
    )?;

    let m_prods = match plan.recursion {
        SubCubicRecursion::SwLevel1 => [
            matmul(ctx, &a00, &b00, false)?,
            matmul(ctx, &a01, &b10, false)?,
            matmul(ctx, &s0, &t0, false)?,
            matmul(ctx, &s1, &t1, false)?,
            matmul(ctx, &s2, &t2, false)?,
            matmul(ctx, &s3, &b11, false)?,
            matmul(ctx, &a11, &t3, false)?,
        ],
        SubCubicRecursion::SwLevel2 => [
            subcubic_level1_raw(ctx, &a00, &b00, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &a01, &b10, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &s0, &t0, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &s1, &t1, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &s2, &t2, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &s3, &b11, cfg.precision, false)?,
            subcubic_level1_raw(ctx, &a11, &t3, cfg.precision, false)?,
        ],
        SubCubicRecursion::Cubic => unreachable!(),
    };

    combine_k4_output_tensor(
        ctx,
        &m_prods,
        m,
        n,
        half_m,
        half_n,
        perm_opt.as_ref().map(|p| p.row_perm.as_slice()),
        perm_opt.as_ref().map(|p| p.inv_row_perm.as_slice()),
        pair_perm_opt.as_deref(),
        inv_pair_perm_opt.as_deref(),
        cfg.precision.preserves_bf16_output(),
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{matmul, swiglu};

    fn pseudo_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            out.push((u - 0.5) * 2.0 * scale);
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn test_subcubic_plan_selection_and_schedules() {
        let cfg = SubCubicConfig::default();
        let p_cubic = SubCubicPlan::select(128, 512, 512, &cfg).unwrap();
        assert_eq!(p_cubic.recursion, SubCubicRecursion::Cubic);
        assert!((p_cubic.theoretical_flop_ratio - 1.0).abs() < 1e-12);
        assert_eq!((p_cubic.k1_count, p_cubic.k4_count), (0, 0));

        let p_sw1 = SubCubicPlan::select(512, 1024, 512, &cfg).unwrap();
        assert_eq!(p_sw1.recursion, SubCubicRecursion::SwLevel1);
        assert!((p_sw1.theoretical_flop_ratio - 0.875).abs() < 1e-12);
        assert_eq!((p_sw1.k1_count, p_sw1.k4_count, p_sw1.sub_gemm_count), (1, 6, 7));

        let p_sw2 = SubCubicPlan::select_for_profile(
            4096,
            4096,
            4096,
            &cfg,
            GpuArchProfile::from_cuda_sm(9, 0),
        )
        .unwrap();
        assert_eq!(p_sw2.recursion, SubCubicRecursion::SwLevel2);
        assert!((p_sw2.theoretical_flop_ratio - 0.765625).abs() < 1e-12);
        assert_eq!(p_sw2.sub_gemm_count, 49);
        assert!(matches!(
            p_sw2.mainloop_schedule,
            MainloopSchedule::WarpSpecializedTmaWgmma { .. }
        ));
    }

    #[test]
    fn test_subcubic_f32_exact_parity_level1_and_level2_even_and_odd() {
        let ctx = ComputeContext::cpu(4).unwrap();

        // Level-1 even (16x16x16) and odd (17x19x13), with and without permutation
        for &(m, k, n) in &[(16usize, 16usize, 16usize), (17, 13, 19)] {
            let av = pseudo_vec(m * k, 101 + m as u64, 1.0);
            let bv = pseudo_vec(k * n, 202 + n as u64, 1.0);
            let a = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &av).unwrap();
            let b = DenseTensor::from_f32_slice(&ctx, &[k as i64, n as i64], &bv).unwrap();
            let want = matmul(&ctx, &a, &b, false).unwrap().to_f32_vec(&ctx).unwrap();

            for &perm in &[false, true] {
                let mut cfg = SubCubicConfig::sw1_f32();
                cfg.enable_permutation = perm;
                let got = subcubic_matmul(&ctx, &a, &b, &cfg)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let err = max_abs_diff(&got, &want);
                assert!(
                    err < 1e-4,
                    "SW Level-1 ({m}x{k}x{n}, perm={perm}) max_abs_err={err} >= 1e-4"
                );
            }
        }

        // Level-2 even (32x32x32) and odd (35x29x33), with and without permutation
        for &(m, k, n) in &[(32usize, 32usize, 32usize), (35, 29, 33)] {
            let av = pseudo_vec(m * k, 303 + m as u64, 0.75);
            let bv = pseudo_vec(k * n, 404 + n as u64, 0.75);
            let a = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &av).unwrap();
            let b = DenseTensor::from_f32_slice(&ctx, &[k as i64, n as i64], &bv).unwrap();
            let want = matmul(&ctx, &a, &b, false).unwrap().to_f32_vec(&ctx).unwrap();

            for &perm in &[false, true] {
                let mut cfg = SubCubicConfig::sw2_f32();
                cfg.enable_permutation = perm;
                let got = subcubic_matmul(&ctx, &a, &b, &cfg)
                    .unwrap()
                    .to_f32_vec(&ctx)
                    .unwrap();
                let err = max_abs_diff(&got, &want);
                assert!(
                    err < 1e-4,
                    "SW Level-2 ({m}x{k}x{n}, perm={perm}) max_abs_err={err} >= 1e-4"
                );
            }
        }
    }

    #[test]
    fn test_subcubic_precomputed_weight_input_sums_exact_parity() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (m, k, n) = (19usize, 21usize, 17usize);
        let av = pseudo_vec(m * k, 501, 0.8);
        let bv = pseudo_vec(k * n, 502, 0.8);
        let a = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &av).unwrap();
        let b = DenseTensor::from_f32_slice(&ctx, &[k as i64, n as i64], &bv).unwrap();

        let cfg = SubCubicConfig::sw1_f32();
        let non_cached = subcubic_matmul(&ctx, &a, &b, &cfg)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();

        let cached_w =
            PrecomputedWeightInputSums::precompute(&ctx, &b, SubCubicPrecisionMode::Fp32, None)
                .unwrap();
        assert!(cached_w.memory_bytes() >= 7 * cached_w.half_k * cached_w.half_n * 4);

        let with_cached = subcubic_matmul_with_cached_weights(&ctx, &a, &cached_w, &cfg)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let err = max_abs_diff(&with_cached, &non_cached);
        assert!(
            err < 1e-5,
            "PrecomputedWeightInputSums parity mismatch: max_abs_err={err}"
        );

        // Also test cached weights with balanced permutation plan
        let perm =
            SubCubicPermutationPlan::build_balanced(None, Some(&bv), m, k, n, cfg.seed).unwrap();
        let cached_w_perm = PrecomputedWeightInputSums::precompute(
            &ctx,
            &b,
            SubCubicPrecisionMode::Fp32,
            Some(&perm),
        )
        .unwrap();
        let with_cached_perm =
            subcubic_matmul_with_cached_weights(&ctx, &a, &cached_w_perm, &cfg)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
        let err_perm = max_abs_diff(&with_cached_perm, &non_cached);
        assert!(
            err_perm < 1e-4,
            "Permuted PrecomputedWeightInputSums parity mismatch: max_abs_err={err_perm}"
        );
    }

    #[test]
    fn test_subcubic_low_precision_bf16_and_fp8_error_control_with_permutation() {
        let ctx = ComputeContext::cpu(4).unwrap();
        let (m, k, n) = (32usize, 32usize, 32usize);

        // 1. Realistic normalized LLM activations (1/sqrt(K)) & linear weights (std ~ 0.04):
        //    verify BF16 & FP8+BF16Out bounded error < 1e-2
        let act_scale = 1.0f32 / (k as f32).sqrt();
        let weight_scale = 0.06f32;
        let av_norm = pseudo_vec(m * k, 601, act_scale);
        let bv_norm = pseudo_vec(k * n, 602, weight_scale);
        let a_norm = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &av_norm).unwrap();
        let b_norm = DenseTensor::from_f32_slice(&ctx, &[k as i64, n as i64], &bv_norm).unwrap();
        let ref_norm = matmul(&ctx, &a_norm, &b_norm, false)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();

        let bf16_norm = subcubic_matmul(&ctx, &a_norm, &b_norm, &SubCubicConfig::sw1_bf16())
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let err_bf16_norm = max_abs_diff(&bf16_norm, &ref_norm);
        assert!(
            err_bf16_norm < 1e-2,
            "BF16 normalized SW-1 error too large: {err_bf16_norm}"
        );

        let fp8_norm =
            subcubic_matmul(&ctx, &a_norm, &b_norm, &SubCubicConfig::sw1_fp8_bf16_out())
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
        let err_fp8_norm = max_abs_diff(&fp8_norm, &ref_norm);
        assert!(
            err_fp8_norm < 1e-2,
            "FP8+BF16Out normalized SW-1 error too large: {err_fp8_norm}"
        );

        // 2. Ill-conditioned heavy-tailed outlier matrix (outliers concentrated in first quadrant):
        //    Verify SubCubicPermutationPlan strictly reduces cancellation error in BOTH BF16 & FP8!
        let mut av_heavy = pseudo_vec(m * k, 701, 0.05);
        let mut bv_heavy = pseudo_vec(k * n, 702, 0.05);
        for r in 0..(m / 2) {
            for c in 0..(k / 2) {
                av_heavy[r * k + c] *= 120.0;
            }
        }
        for r in 0..(k / 2) {
            for c in 0..(n / 2) {
                bv_heavy[r * n + c] *= 120.0;
            }
        }
        let a_h = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &av_heavy).unwrap();
        let b_h = DenseTensor::from_f32_slice(&ctx, &[k as i64, n as i64], &bv_heavy).unwrap();
        let ref_h = matmul(&ctx, &a_h, &b_h, false)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();

        // Check non-outlier bottom-right quadrant C11 where unpermuted Winograd suffers massive
        // swamping from the 120x outliers in A00/B00!
        let c11_err = |cand: &[f32]| -> f32 {
            let mut mx = 0.0f32;
            for r in (m / 2)..m {
                for c in (n / 2)..n {
                    let idx = r * n + c;
                    mx = mx.max((cand[idx] - ref_h[idx]).abs());
                }
            }
            mx
        };

        let mut cfg_bf16_noperm = SubCubicConfig::sw1_bf16();
        cfg_bf16_noperm.enable_permutation = false;
        let bf16_noperm = subcubic_matmul(&ctx, &a_h, &b_h, &cfg_bf16_noperm)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let bf16_perm = subcubic_matmul(&ctx, &a_h, &b_h, &SubCubicConfig::sw1_bf16())
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert!(
            c11_err(&bf16_perm) < c11_err(&bf16_noperm),
            "Balanced permutation should reduce BF16 C11 cancellation error: perm={} vs noperm={}",
            c11_err(&bf16_perm),
            c11_err(&bf16_noperm)
        );

        let mut cfg_fp8_noperm = SubCubicConfig::sw1_fp8_bf16_out();
        cfg_fp8_noperm.enable_permutation = false;
        let fp8_noperm = subcubic_matmul(&ctx, &a_h, &b_h, &cfg_fp8_noperm)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        let fp8_perm = subcubic_matmul(&ctx, &a_h, &b_h, &SubCubicConfig::sw1_fp8_bf16_out())
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert!(
            c11_err(&fp8_perm) < c11_err(&fp8_noperm),
            "Balanced permutation should reduce FP8 C11 cancellation error: perm={} vs noperm={}",
            c11_err(&fp8_perm),
            c11_err(&fp8_noperm)
        );

        // FP4 E2M1 + BF16Out smoke & finite check
        let fp4_norm =
            subcubic_matmul(&ctx, &a_norm, &b_norm, &SubCubicConfig::sw1_fp4_bf16_out())
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
        assert!(fp4_norm.iter().all(|v| v.is_finite()));
        assert!(max_abs_diff(&fp4_norm, &ref_norm) < 0.05);
    }

    #[test]
    fn test_subcubic_matmul_swiglu_fused_exact_parity() {
        let ctx = ComputeContext::cpu(4).unwrap();

        // Test both even (16x16, D_ff=12) and odd (17x15, D_ff=11) dimensions across Level-1 & Level-2
        for &(m, k, d_ff) in &[(16usize, 16usize, 12usize), (17, 15, 11), (32, 24, 18)] {
            let xv = pseudo_vec(m * k, 801 + m as u64, 0.5);
            let w_up_v = pseudo_vec(k * d_ff, 802 + d_ff as u64, 0.5);
            let w_gate_v = pseudo_vec(k * d_ff, 803 + k as u64, 0.5);

            let x = DenseTensor::from_f32_slice(&ctx, &[m as i64, k as i64], &xv).unwrap();
            let w_up =
                DenseTensor::from_f32_slice(&ctx, &[k as i64, d_ff as i64], &w_up_v).unwrap();
            let w_gate =
                DenseTensor::from_f32_slice(&ctx, &[k as i64, d_ff as i64], &w_gate_v).unwrap();

            let up = matmul(&ctx, &x, &w_up, false).unwrap();
            let gate = matmul(&ctx, &x, &w_gate, false).unwrap();
            let want = swiglu(&ctx, &gate, &up).unwrap().to_f32_vec(&ctx).unwrap();

            let w_interleaved = pack_swiglu_interleaved_weights(&ctx, &w_up, &w_gate).unwrap();
            assert_eq!(w_interleaved.dims()[..2], [k, 2 * d_ff]);

            for &(cfg, label) in &[
                (SubCubicConfig::sw1_f32(), "sw1_noperm"),
                (
                    SubCubicConfig {
                        enable_permutation: true,
                        ..SubCubicConfig::sw1_f32()
                    },
                    "sw1_perm",
                ),
                (SubCubicConfig::sw2_f32(), "sw2_noperm"),
            ] {
                let got_t = subcubic_matmul_swiglu_fused(&ctx, &x, &w_interleaved, &cfg).unwrap();
                assert_eq!(got_t.dims()[..2], [m, d_ff]);
                let got = got_t.to_f32_vec(&ctx).unwrap();
                let err = max_abs_diff(&got, &want);
                assert!(
                    err < 1e-4,
                    "subcubic_matmul_swiglu_fused ({m}x{k} -> D_ff={d_ff}, {label}) max_abs_err={err} >= 1e-4"
                );
            }
        }
    }

    #[test]
    fn test_subcubic_cuda_kernel_symbols_present() {
        let src = crate::kernels::subcubic_cuda::SUBCUBIC_SW_CUDA_SRC;
        for sym in [
            "synop_subcubic_k1_input_sums_f32",
            "synop_subcubic_w_input_sums_f32",
            "synop_subcubic_k4_output_combine_evt_f32",
            "synop_evt_tiled_gemm_f32",
        ] {
            assert!(
                src.contains(sym),
                "SUBCUBIC_SW_CUDA_SRC missing required kernel entrypoint: {sym}"
            );
        }
    }
}
