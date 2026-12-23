//! Class `125` — Forward-Mode Automatic Differentiation (`DiffLevelId`, 12B `ForwardDualGuard`,
//! Lock-Free Arbitrary-Nesting `DualTensor`, `jvp`, `HvpLinearOperator impl synop_tensor::LinearOperator`,
//! and `HigherOrderComposer` for exact k-th order derivatives).

use core::cell::RefCell;
use core::marker::PhantomData;
use core::num::NonZeroU32;
use core::sync::atomic::{AtomicU32, Ordering};

use synop_compute::{
    activation, activation_bwd, add, binary_broadcast, matmul_ex, permute_nd, softmax,
    sum_dim, unary_math, ActivationOp, BinaryBroadcastOp, ComputeContext, ComputeError,
    ComputeResult, DenseTensor, UnaryMathOp,
};
use synop_dtype::ScalarDType;
use synop_hal::DeviceHandle;
use synop_tensor::{LinearOperator, Tensor, TensorError, TensorResult};

static NEXT_DIFF_LEVEL: AtomicU32 = AtomicU32::new(1);

thread_local! {
    static ACTIVE_LEVEL_STACK: RefCell<Vec<DiffLevelId>> = const { RefCell::new(Vec::new()) };
}

/// 4B `NonZeroU32` forward-mode differentiation level (`Option<DiffLevelId>` == 4B via NPO).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DiffLevelId(NonZeroU32);

impl DiffLevelId {
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn from_nonzero(v: NonZeroU32) -> Self {
        Self(v)
    }

    pub const fn raw(self) -> u32 {
        self.0.get()
    }
}

/// Class `125` `ForwardDualGuard`: `#[repr(C)]` Rust Layout Lock, **EXACT 12B**, `align(4)`, `!Send + !Sync`.
#[repr(C)]
pub struct ForwardDualGuard {
    level: DiffLevelId,
    parent_level: Option<DiffLevelId>,
    nesting_depth: u16,
    active: bool,
    _pad: u8,
    _not_send_sync: PhantomData<*const ()>,
}

const _: () = {
    assert!(core::mem::size_of::<DiffLevelId>() == 4);
    assert!(core::mem::size_of::<Option<DiffLevelId>>() == 4);
    assert!(core::mem::size_of::<ForwardDualGuard>() == 12);
    assert!(core::mem::align_of::<ForwardDualGuard>() == 4);
};

impl ForwardDualGuard {
    pub const MAX_NESTING_DEPTH: u16 = 32;

    pub fn enter() -> ComputeResult<Self> {
        let raw = NEXT_DIFF_LEVEL.fetch_add(1, Ordering::Relaxed);
        let level = DiffLevelId::new(raw.max(1)).ok_or(ComputeError::InvalidArgument(
            "DiffLevelId must be non-zero",
        ))?;
        let (parent_level, nesting_depth) = ACTIVE_LEVEL_STACK.with(|st| {
            let mut v = st.borrow_mut();
            if v.len() >= Self::MAX_NESTING_DEPTH as usize {
                return Err(ComputeError::InvalidArgument(
                    "ForwardDualGuard exceeded MAX_NESTING_DEPTH (32)",
                ));
            }
            let parent = v.last().copied();
            v.push(level);
            Ok((parent, v.len() as u16))
        })?;
        Ok(Self {
            level,
            parent_level,
            nesting_depth,
            active: true,
            _pad: 0,
            _not_send_sync: PhantomData,
        })
    }

    pub fn current_level() -> Option<DiffLevelId> {
        ACTIVE_LEVEL_STACK.with(|st| st.borrow().last().copied())
    }

    pub const fn level(&self) -> DiffLevelId {
        self.level
    }

    pub const fn parent_level(&self) -> Option<DiffLevelId> {
        self.parent_level
    }

    pub const fn nesting_depth(&self) -> u16 {
        self.nesting_depth
    }

    pub fn make_dual(&self, primal: DenseTensor, tangent: DenseTensor) -> ComputeResult<DualTensor> {
        DualTensor::new(primal, self.level, tangent)
    }

    pub fn unpack_tangent(&self, dual: &DualTensor) -> Option<DenseTensor> {
        dual.tangent_at(self.level).cloned()
    }
}

impl Drop for ForwardDualGuard {
    fn drop(&mut self) {
        if self.active {
            ACTIVE_LEVEL_STACK.with(|st| {
                let mut v = st.borrow_mut();
                if let Some(pos) = v.iter().rposition(|&l| l == self.level) {
                    v.remove(pos);
                }
            });
            self.active = false;
        }
    }
}

// ============================================================================
// Lock-Free Immutable Arbitrary-Nesting DualTensor (1st, 2nd, ..., k-th Order!)
// ============================================================================

/// Recursive dual number over `DenseTensor` supporting arbitrary nested forward-mode
/// differentiation (JVP, 2nd-order HVP, 3rd/4th-order PINN derivatives) on CPU & RTX 6000 Ada!
///
/// Representation: at level `L` (the highest active level), a dual value is `p + t * eps_L`,
/// where BOTH `p` and `t` may themselves carry lower-level tangents (represented cleanly as
/// a bitmask-indexed tangent map over distinct `DiffLevelId`s: `2^k` truncated Taylor jet!).
#[derive(Clone)]
pub struct DualTensor {
    primal: DenseTensor,
    /// Sorted by bitset of `DiffLevelId`s (`subset: Vec<DiffLevelId>`, non-empty).
    /// For 1st-order AD at level `L1`: `[([L1], tangent)]`.
    /// For 2nd-order AD at levels `L1 < L2`: `[([L1], d1), ([L2], d2), ([L1, L2], d12)]`!
    jets: Vec<(Vec<DiffLevelId>, DenseTensor)>,
}

fn same_shape(a: &DenseTensor, b: &DenseTensor) -> bool {
    a.rank() == b.rank() && a.dims()[..a.rank()] == b.dims()[..b.rank()]
}

fn shape_i64(t: &DenseTensor) -> Vec<i64> {
    t.dims()[..t.rank()].iter().map(|&d| d as i64).collect()
}

fn disjoint_union(a: &[DiffLevelId], b: &[DiffLevelId]) -> Option<Vec<DiffLevelId>> {
    // Returns sorted union iff `a` and `b` are disjoint (since eps_i^2 == 0!).
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            return None; // Nilpotent: eps_i * eps_i = 0!
        } else if a[i] < b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    Some(out)
}

fn accumulate_jet(
    ctx: &ComputeContext,
    jets: &mut Vec<(Vec<DiffLevelId>, DenseTensor)>,
    key: Vec<DiffLevelId>,
    val: DenseTensor,
) -> ComputeResult<()> {
    if let Some((_, existing)) = jets.iter_mut().find(|(k, _)| k == &key) {
        *existing = add(ctx, existing, &val)?;
    } else {
        jets.push((key, val));
        jets.sort_by(|(a, _), (b, _)| a.cmp(b));
    }
    Ok(())
}

impl DualTensor {
    pub fn constant(primal: DenseTensor) -> Self {
        Self {
            primal,
            jets: Vec::new(),
        }
    }

    pub fn new(
        primal: DenseTensor,
        level: DiffLevelId,
        tangent: DenseTensor,
    ) -> ComputeResult<Self> {
        if !same_shape(&primal, &tangent) {
            return Err(ComputeError::InvalidArgument(
                "DualTensor primal and tangent shapes must match",
            ));
        }
        Ok(Self {
            primal,
            jets: vec![(vec![level], tangent)],
        })
    }

    pub fn with_tangent(
        &self,
        ctx: &ComputeContext,
        level: DiffLevelId,
        tangent: DenseTensor,
    ) -> ComputeResult<Self> {
        if !same_shape(&self.primal, &tangent) {
            return Err(ComputeError::InvalidArgument("DualTensor tangent shape mismatch"));
        }
        let mut out = self.clone();
        accumulate_jet(ctx, &mut out.jets, vec![level], tangent)?;
        Ok(out)
    }

    pub fn primal(&self) -> &DenseTensor {
        &self.primal
    }

    pub fn into_primal(self) -> DenseTensor {
        self.primal
    }

    pub fn tangent_at(&self, level: DiffLevelId) -> Option<&DenseTensor> {
        self.jets
            .iter()
            .find(|(k, _)| k.len() == 1 && k[0] == level)
            .map(|(_, t)| t)
    }

    /// Retrieves a mixed higher-order partial derivative `d^k f / (d eps_{l1} ... d eps_{lk})`.
    pub fn mixed_derivative(&self, levels: &[DiffLevelId]) -> Option<&DenseTensor> {
        let mut sorted = levels.to_vec();
        sorted.sort();
        self.jets
            .iter()
            .find(|(k, _)| k == &sorted)
            .map(|(_, t)| t)
    }

    pub fn nesting_order(&self) -> usize {
        self.jets.iter().map(|(k, _)| k.len()).max().unwrap_or(0)
    }

    /// Splits `self` along its highest differentiation level `L` into `(lower_primal, lower_tangent)`
    /// so every nonlinear unary rule `f(a + b eps_L) = f(a) + f'(a) * b * eps_L` automatically works
    /// to ARBITRARY nesting depth (1st, 2nd, 3rd, 4th order) — INCLUDING when the 1st-order term
    /// `([L], t)` is absent/zero while higher-order mixed terms `([L1, L], d12)` are present!
    fn split_top_level(
        &self,
        ctx: &ComputeContext,
    ) -> ComputeResult<Option<(DiffLevelId, DualTensor, DualTensor)>> {
        let Some(max_lvl) = self
            .jets
            .iter()
            .flat_map(|(k, _)| k.iter().copied())
            .max()
        else {
            return Ok(None);
        };
        let mut lower_jets = Vec::new();
        let mut tang_primal: Option<DenseTensor> = None;
        let mut tang_jets = Vec::new();
        for (k, t) in &self.jets {
            if let Some(pos) = k.iter().position(|&l| l == max_lvl) {
                let mut rest = k.clone();
                rest.remove(pos);
                if rest.is_empty() {
                    tang_primal = Some(t.clone());
                } else {
                    tang_jets.push((rest, t.clone()));
                }
            } else {
                lower_jets.push((k.clone(), t.clone()));
            }
        }
        let tp = match tang_primal {
            Some(t) => t,
            None => DenseTensor::zeros_f32(ctx, &shape_i64(&self.primal))?,
        };
        Ok(Some((
            max_lvl,
            DualTensor {
                primal: self.primal.clone(),
                jets: lower_jets,
            },
            DualTensor {
                primal: tp,
                jets: tang_jets,
            },
        )))
    }

    fn merge_top_level(
        ctx: &ComputeContext,
        level: DiffLevelId,
        lo: DualTensor,
        hi: DualTensor,
    ) -> ComputeResult<DualTensor> {
        let mut jets = lo.jets;
        accumulate_jet(ctx, &mut jets, vec![level], hi.primal)?;
        for (mut k, t) in hi.jets {
            k.push(level);
            k.sort();
            accumulate_jet(ctx, &mut jets, k, t)?;
        }
        Ok(DualTensor {
            primal: lo.primal,
            jets,
        })
    }

    // ---- Linear & Bilinear Dual Operations ----

    pub fn add(&self, ctx: &ComputeContext, rhs: &Self) -> ComputeResult<Self> {
        let primal = binary_broadcast(ctx, &self.primal, &rhs.primal, BinaryBroadcastOp::Add)?;
        let mut jets = self.jets.clone();
        for (k, t) in &rhs.jets {
            if let Some((_, ex)) = jets.iter_mut().find(|(ek, _)| ek == k) {
                *ex = binary_broadcast(ctx, ex, t, BinaryBroadcastOp::Add)?;
            } else {
                jets.push((k.clone(), t.clone()));
            }
        }
        jets.sort_by(|(a, _), (b, _)| a.cmp(b));
        Ok(Self { primal, jets })
    }

    pub fn sub(&self, ctx: &ComputeContext, rhs: &Self) -> ComputeResult<Self> {
        let neg_rhs = rhs.scale(ctx, -1.0)?;
        self.add(ctx, &neg_rhs)
    }

    /// 100% device-resident scalar scaling (zero GPU->CPU host roundtrip!).
    pub fn scale(&self, ctx: &ComputeContext, s: f32) -> ComputeResult<Self> {
        let st = DenseTensor::from_f32_slice(ctx, &[1], &[s])?;
        let primal = binary_broadcast(ctx, &self.primal, &st, BinaryBroadcastOp::Mul)?;
        let mut jets = Vec::with_capacity(self.jets.len());
        for (k, t) in &self.jets {
            jets.push((
                k.clone(),
                binary_broadcast(ctx, t, &st, BinaryBroadcastOp::Mul)?,
            ));
        }
        Ok(Self { primal, jets })
    }

    pub fn add_scalar(&self, ctx: &ComputeContext, c: f32) -> ComputeResult<Self> {
        let ct = DenseTensor::from_f32_slice(ctx, &[1], &[c])?;
        let primal = binary_broadcast(ctx, &self.primal, &ct, BinaryBroadcastOp::Add)?;
        Ok(Self {
            primal,
            jets: self.jets.clone(),
        })
    }

    /// Exact arbitrary-order Leibniz product rule: `(Σ a_S eps_S) * (Σ b_T eps_T) = Σ_{S ∩ T = ∅} (a_S * b_T) eps_{S ∪ T}`.
    pub fn mul(&self, ctx: &ComputeContext, rhs: &Self) -> ComputeResult<Self> {
        let primal = binary_broadcast(ctx, &self.primal, &rhs.primal, BinaryBroadcastOp::Mul)?;
        let mut jets = Vec::new();
        // a_0 * b_T
        for (kb, tb) in &rhs.jets {
            let prod = binary_broadcast(ctx, &self.primal, tb, BinaryBroadcastOp::Mul)?;
            accumulate_jet(ctx, &mut jets, kb.clone(), prod)?;
        }
        // a_S * b_0
        for (ka, ta) in &self.jets {
            let prod = binary_broadcast(ctx, ta, &rhs.primal, BinaryBroadcastOp::Mul)?;
            accumulate_jet(ctx, &mut jets, ka.clone(), prod)?;
        }
        // a_S * b_T for disjoint S, T
        for (ka, ta) in &self.jets {
            for (kb, tb) in &rhs.jets {
                if let Some(u) = disjoint_union(ka, kb) {
                    let prod = binary_broadcast(ctx, ta, tb, BinaryBroadcastOp::Mul)?;
                    accumulate_jet(ctx, &mut jets, u, prod)?;
                }
            }
        }
        Ok(Self { primal, jets })
    }

    /// Exact arbitrary-order matrix multiplication JVP: `d(A @ B) = dA @ B + A @ dB + ...`.
    pub fn matmul(&self, ctx: &ComputeContext, rhs: &Self) -> ComputeResult<Self> {
        let primal = matmul_ex(ctx, &self.primal, &rhs.primal, false, false)?;
        let mut jets = Vec::new();
        for (kb, tb) in &rhs.jets {
            let prod = matmul_ex(ctx, &self.primal, tb, false, false)?;
            accumulate_jet(ctx, &mut jets, kb.clone(), prod)?;
        }
        for (ka, ta) in &self.jets {
            let prod = matmul_ex(ctx, ta, &rhs.primal, false, false)?;
            accumulate_jet(ctx, &mut jets, ka.clone(), prod)?;
        }
        for (ka, ta) in &self.jets {
            for (kb, tb) in &rhs.jets {
                if let Some(u) = disjoint_union(ka, kb) {
                    let prod = matmul_ex(ctx, ta, tb, false, false)?;
                    accumulate_jet(ctx, &mut jets, u, prod)?;
                }
            }
        }
        Ok(Self { primal, jets })
    }

    // ---- View / Shape Transformations (Zero-Copy / Device-Resident) ----

    pub fn reshape(&self, dims: &[i64]) -> ComputeResult<Self> {
        let primal = self.primal.reshape(dims)?;
        let mut jets = Vec::with_capacity(self.jets.len());
        for (k, t) in &self.jets {
            jets.push((k.clone(), t.reshape(dims)?));
        }
        Ok(Self { primal, jets })
    }

    pub fn transpose(&self, ctx: &ComputeContext, dim0: usize, dim1: usize) -> ComputeResult<Self> {
        let r = self.primal.rank();
        let mut perm: Vec<usize> = (0..r).collect();
        perm.swap(dim0, dim1);
        let primal = permute_nd(ctx, &self.primal, &perm)?;
        let mut jets = Vec::with_capacity(self.jets.len());
        for (k, t) in &self.jets {
            jets.push((k.clone(), permute_nd(ctx, t, &perm)?));
        }
        Ok(Self { primal, jets })
    }

    // ---- Recursive Arbitrary-Order Nonlinear Elementary & DL Rules ----

    /// Reciprocal `1 / x`: `(1/(a + b eps)) = (1/a) - (b / a^2) eps` (arbitrary k-th order!).
    pub fn recip(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            let one = DenseTensor::from_f32_slice(ctx, &[1], &[1.0])?;
            return Ok(Self::constant(binary_broadcast(
                ctx,
                &one,
                &self.primal,
                BinaryBroadcastOp::Div,
            )?));
        };
        let r_lo = lo.recip(ctx)?;
        let r_lo_sq = r_lo.mul(ctx, &r_lo)?;
        let d_hi = r_lo_sq.mul(ctx, &hi)?.scale(ctx, -1.0)?;
        Self::merge_top_level(ctx, lvl, r_lo, d_hi)
    }

    /// Exact arbitrary-order quotient `self / rhs = self * recip(rhs)`.
    pub fn div(&self, ctx: &ComputeContext, rhs: &Self) -> ComputeResult<Self> {
        let inv = rhs.recip(ctx)?;
        self.mul(ctx, &inv)
    }

    /// Natural logarithm `ln(a + b eps) = ln(a) + (b / a) eps` (arbitrary k-th order!).
    pub fn log(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            return Ok(Self::constant(unary_math(ctx, &self.primal, UnaryMathOp::Log)?));
        };
        let l_lo = lo.log(ctx)?;
        let d_hi = hi.div(ctx, &lo)?;
        Self::merge_top_level(ctx, lvl, l_lo, d_hi)
    }

    /// Square root `sqrt(a + b eps) = sqrt(a) + (b / (2 sqrt(a))) eps` (arbitrary k-th order!).
    pub fn sqrt(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            return Ok(Self::constant(unary_math(ctx, &self.primal, UnaryMathOp::Sqrt)?));
        };
        let s_lo = lo.sqrt(ctx)?;
        let denom = s_lo.scale(ctx, 2.0)?;
        let d_hi = hi.div(ctx, &denom)?;
        Self::merge_top_level(ctx, lvl, s_lo, d_hi)
    }

    /// `sin(a + b eps) = sin(a) + cos(a) * b * eps` (valid to arbitrary k-th order!).
    pub fn sin(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            return Ok(Self::constant(unary_math(ctx, &self.primal, UnaryMathOp::Sin)?));
        };
        let s_lo = lo.sin(ctx)?;
        let c_lo = lo.cos(ctx)?;
        let d_hi = c_lo.mul(ctx, &hi)?;
        Self::merge_top_level(ctx, lvl, s_lo, d_hi)
    }

    /// `cos(a + b eps) = cos(a) - sin(a) * b * eps` (valid to arbitrary k-th order!).
    pub fn cos(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            return Ok(Self::constant(unary_math(ctx, &self.primal, UnaryMathOp::Cos)?));
        };
        let c_lo = lo.cos(ctx)?;
        let s_lo = lo.sin(ctx)?;
        let d_hi = s_lo.mul(ctx, &hi)?.scale(ctx, -1.0)?;
        Self::merge_top_level(ctx, lvl, c_lo, d_hi)
    }

    /// `exp(a + b eps) = exp(a) + exp(a) * b * eps` (valid to arbitrary k-th order!).
    pub fn exp(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            return Ok(Self::constant(unary_math(ctx, &self.primal, UnaryMathOp::Exp)?));
        };
        let e_lo = lo.exp(ctx)?;
        let d_hi = e_lo.mul(ctx, &hi)?;
        Self::merge_top_level(ctx, lvl, e_lo, d_hi)
    }

    /// `tanh(a + b eps) = tanh(a) + (1 - tanh(a)^2) * b * eps` (valid to arbitrary k-th order!).
    pub fn tanh(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            return Ok(Self::constant(activation(ctx, &self.primal, ActivationOp::Tanh)?));
        };
        let t_lo = lo.tanh(ctx)?;
        let t2 = t_lo.mul(ctx, &t_lo)?;
        let one_minus_t2 = t2.scale(ctx, -1.0)?.add_scalar(ctx, 1.0)?;
        let d_hi = one_minus_t2.mul(ctx, &hi)?;
        Self::merge_top_level(ctx, lvl, t_lo, d_hi)
    }

    /// `sigmoid(x) = 1 / (1 + exp(-x))` — smooth to arbitrary k-th order!
    pub fn sigmoid(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            return Ok(Self::constant(activation(ctx, &self.primal, ActivationOp::Sigmoid)?));
        };
        let s_lo = lo.sigmoid(ctx)?;
        let one_minus_s = s_lo.scale(ctx, -1.0)?.add_scalar(ctx, 1.0)?;
        let d_hi = s_lo.mul(ctx, &one_minus_s)?.mul(ctx, &hi)?;
        Self::merge_top_level(ctx, lvl, s_lo, d_hi)
    }

    /// `silu(x) = x * sigmoid(x)` — smooth to arbitrary k-th order!
    pub fn silu(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let s = self.sigmoid(ctx)?;
        self.mul(ctx, &s)
    }

    /// `gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` — smooth to arbitrary k-th order!
    pub fn gelu(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let x3 = self.pow_u32(ctx, 3)?;
        let inner = self
            .add(ctx, &x3.scale(ctx, 0.044715)?)?
            .scale(ctx, 0.797_884_6)?; // sqrt(2/pi)
        let t = inner.tanh(ctx)?.add_scalar(ctx, 1.0)?;
        self.mul(ctx, &t)?.scale(ctx, 0.5)
    }

    /// `relu(x)` — exact piecewise-linear JVP using GPU-native `activation_bwd(..., Relu)`.
    pub fn relu(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let primal = activation(ctx, &self.primal, ActivationOp::Relu)?;
        let mut jets = Vec::with_capacity(self.jets.len());
        for (k, t) in &self.jets {
            // ReLU is piecewise linear so every derivative order scales by indicator(primal > 0)
            let masked = activation_bwd(ctx, t, &self.primal, ActivationOp::Relu)?;
            jets.push((k.clone(), masked));
        }
        Ok(Self { primal, jets })
    }

    /// Last-axis `softmax(x)` JVP: `d(softmax(x)) = y * (dx - sum_last(y * dx))` (arbitrary k-th order!).
    pub fn softmax_last(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let Some((lvl, lo, hi)) = self.split_top_level(ctx)? else {
            return Ok(Self::constant(softmax(ctx, &self.primal)?));
        };
        let y_lo = lo.softmax_last(ctx)?;
        let y_hi = y_lo.mul(ctx, &hi)?;
        let last_dim = y_lo.primal().rank().saturating_sub(1);
        let sum_y_hi = y_hi.sum_axis(ctx, last_dim, true)?;
        let diff = hi.sub(ctx, &sum_y_hi)?;
        let d_hi = y_lo.mul(ctx, &diff)?;
        Self::merge_top_level(ctx, lvl, y_lo, d_hi)
    }

    /// 100% device-resident axis sum preserving all jets.
    pub fn sum_axis(&self, ctx: &ComputeContext, dim: usize, keepdim: bool) -> ComputeResult<Self> {
        let primal = sum_dim(ctx, &self.primal, dim, keepdim)?;
        let mut jets = Vec::with_capacity(self.jets.len());
        for (k, t) in &self.jets {
            jets.push((k.clone(), sum_dim(ctx, t, dim, keepdim)?));
        }
        Ok(Self { primal, jets })
    }

    /// `pow_int(self, p)` for positive integer exponent `p` via binary exponentiation.
    pub fn pow_u32(&self, ctx: &ComputeContext, mut exp: u32) -> ComputeResult<Self> {
        if exp == 0 {
            let ones = DenseTensor::from_f32_slice(
                ctx,
                &shape_i64(&self.primal),
                &vec![1.0f32; self.primal.numel()],
            )?;
            return Ok(Self::constant(ones));
        }
        let mut base = self.clone();
        let mut acc: Option<Self> = None;
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = Some(match acc {
                    Some(a) => a.mul(ctx, &base)?,
                    None => base.clone(),
                });
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(ctx, &base)?;
            }
        }
        acc.ok_or(ComputeError::InvalidArgument(
            "pow_u32 accumulator unexpectedly empty",
        ))
    }

    /// 100% device-resident sum of all elements into a `[1]` scalar `DualTensor` (zero GPU->CPU roundtrip!).
    pub fn sum_all(&self, ctx: &ComputeContext) -> ComputeResult<Self> {
        let sum_one = |t: &DenseTensor| -> ComputeResult<DenseTensor> {
            let flat = t.reshape(&[t.numel() as i64])?;
            sum_dim(ctx, &flat, 0, true)
        };
        let primal = sum_one(&self.primal)?;
        let mut jets = Vec::with_capacity(self.jets.len());
        for (k, t) in &self.jets {
            jets.push((k.clone(), sum_one(t)?));
        }
        Ok(Self { primal, jets })
    }
}

// ============================================================================
// High-Level Forward-Mode JVP, HigherOrderComposer & HvpLinearOperator
// ============================================================================

/// Computes exact `(f(x), J_f(x) @ v)` in a single forward pass using [`ForwardDualGuard`].
pub fn jvp<F>(
    ctx: &ComputeContext,
    f: F,
    primal: &DenseTensor,
    tangent: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)>
where
    F: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor>,
{
    let guard = ForwardDualGuard::enter()?;
    let x_dual = guard.make_dual(primal.clone(), tangent.clone())?;
    let y_dual = f(ctx, &x_dual)?;
    let tang = match guard.unpack_tangent(&y_dual) {
        Some(t) => t,
        None => DenseTensor::zeros_f32(ctx, &shape_i64(y_dual.primal()))?,
    };
    Ok((y_dual.into_primal(), tang))
}

/// Computes exact k-th order directional derivative `d^k/dt^k f(x + t*v)|_{t=0}` by nesting `k`
/// distinct [`ForwardDualGuard`] levels!
pub fn kth_directional_derivative<F>(
    ctx: &ComputeContext,
    f: F,
    x: &DenseTensor,
    v: &DenseTensor,
    order: usize,
) -> ComputeResult<DenseTensor>
where
    F: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor>,
{
    if order == 0 {
        let y = f(ctx, &DualTensor::constant(x.clone()))?;
        return Ok(y.into_primal());
    }
    let mut guards = Vec::with_capacity(order);
    let mut levels = Vec::with_capacity(order);
    let mut dual = DualTensor::constant(x.clone());
    for _ in 0..order {
        let g = ForwardDualGuard::enter()?;
        let lvl = g.level();
        dual = dual.with_tangent(ctx, lvl, v.clone())?;
        levels.push(lvl);
        guards.push(g);
    }
    let y = f(ctx, &dual)?;
    let out = match y.mixed_derivative(&levels) {
        Some(t) => t.clone(),
        None => DenseTensor::zeros_f32(ctx, &shape_i64(y.primal()))?,
    };
    Ok(out)
}

/// Class `125` `HvpLinearOperator` (`impl synop_tensor::LinearOperator`!):
/// Matrix-free Hessian-Vector Product operator `v -> H(x) @ v` where `grad_fn(x)` computes `∇f(x)`
/// using `DualTensor` (Forward-over-Reverse exact HVP, zero `n x n` Hessian materialization!).
///
/// Directly plugs into Layer 2's `KrylovIterativeSolver::solve_cg` (Newton-CG) and
/// `RandomizedSpectralEngine::randomized_eigh` / `hutchinson_trace`!
pub struct HvpLinearOperator<G>
where
    G: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor> + Send + Sync,
{
    point: DenseTensor,
    grad_fn: G,
    dim: usize,
    device: DeviceHandle,
    dtype: ScalarDType,
}

impl<G> HvpLinearOperator<G>
where
    G: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor> + Send + Sync,
{
    pub fn new(point: DenseTensor, grad_fn: G) -> Self {
        let dim = point.numel();
        let device = point.device();
        let dtype = point.dtype();
        Self {
            point,
            grad_fn,
            dim,
            device,
            dtype,
        }
    }
}

impl<G> LinearOperator for HvpLinearOperator<G>
where
    G: Fn(&ComputeContext, &DualTensor) -> ComputeResult<DualTensor> + Send + Sync,
{
    fn shape(&self) -> (usize, usize) {
        (self.dim, self.dim)
    }

    fn dtype(&self) -> ScalarDType {
        self.dtype
    }

    fn device(&self) -> DeviceHandle {
        self.device
    }

    fn is_symmetric(&self) -> bool {
        true
    }

    fn matvec(&self, ctx: &ComputeContext, v: &Tensor) -> TensorResult<Tensor> {
        let (_, hv) = jvp(ctx, &self.grad_fn, &self.point, v.as_dense())
            .map_err(|e| TensorError::Compute(format!("HvpLinearOperator::matvec: {e:?}")))?;
        Ok(Tensor::from_dense(hv))
    }

    fn rmatvec(&self, ctx: &ComputeContext, v: &Tensor) -> TensorResult<Tensor> {
        // Hessian of C^2 scalar loss is symmetric: H^T v == H v
        self.matvec(ctx, v)
    }
}
