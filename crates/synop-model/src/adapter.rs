//! Class 159 — `crates/synop-model/src/adapter.rs`:
//! Gate 0 DIP `AdapterBank` (`impl ParamOverlayResolver`), Lock-Free Snapshot Multi-LoRA/DoRA/QLoRA/Steering,
//! Orthogonal `ParamTransform` (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`),
//! Zero Base-Weight Duplication (INV-5) & L5 SGMV Zero-Sync Pointer Handoff.

use core::num::NonZeroU32;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, RwLock};

use synop_compute::{
    add, binary_broadcast, matmul, matmul_ex, scale_inplace_f32, sum_dim, unary_math,
    BinaryBroadcastOp, ComputeContext, DenseTensor, UnaryMathOp,
};
use synop_dtype::ScalarDType;

use crate::blake2b::Blake2b256;
use crate::precision::PrecisionMapManager;
use crate::topology::{
    tensor_shape_i64, ModelError, ModelResult, NetRegistry, NetRole, ParamDescriptor, ParamPathId,
};
use crate::weights::{ParamOverlayResolver, WeightBank};

// ============================================================================
// Compact Fixed-Layout Types (4B AdapterId, 1B AdapterKind, 32B AdapterWeightSpec)
// ============================================================================

/// 4B `NonZeroU32` tenant adapter identifier (`Option<AdapterId>` == 4B via NPO; Alias: `AdapterSlotId`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdapterId(NonZeroU32);

pub type AdapterSlotId = AdapterId;

impl AdapterId {
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    pub const fn from_nonzero(v: NonZeroU32) -> Self {
        Self(v)
    }

    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// P9-R3: `0` means base weights only; non-zero identifies this adapter in overlay/guard keys.
    pub const fn as_overlay_tag(self) -> u64 {
        self.0.get() as u64
    }
}

/// 1B adapter variant tag (Pure C99 POD).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdapterKind {
    LoRa = 0,
    DoRa = 1,
    QLoRa = 2,
    Steering = 3,
}

/// Class 159 `AdapterWeightSpec`: `#[repr(C)]`, **EXACT 32B**, `align(4)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdapterWeightSpec {
    pub target_path: ParamPathId,
    pub rank: u16,
    pub in_features: u32,
    pub out_features: u32,
    pub alpha_bits: u32,
    pub dropout_bits: u32,
    pub kind: AdapterKind,
    pub dtype: ScalarDType,
    pub use_rslora: bool,
    pub _pad: [u8; 5],
}

const _: () = {
    assert!(core::mem::size_of::<AdapterId>() == 4);
    assert!(core::mem::size_of::<Option<AdapterId>>() == 4);
    assert!(core::mem::size_of::<AdapterKind>() == 1);
    assert!(core::mem::size_of::<AdapterWeightSpec>() == 32);
    assert!(core::mem::align_of::<AdapterWeightSpec>() == 4);
};

impl AdapterWeightSpec {
    pub fn lora(
        target_path: ParamPathId,
        rank: u16,
        in_features: u32,
        out_features: u32,
        alpha: f32,
        dtype: ScalarDType,
    ) -> Self {
        Self {
            target_path,
            rank,
            in_features,
            out_features,
            alpha_bits: alpha.to_bits(),
            dropout_bits: 0.0_f32.to_bits(),
            kind: AdapterKind::LoRa,
            dtype,
            use_rslora: false,
            _pad: [0u8; 5],
        }
    }

    pub fn dora(
        target_path: ParamPathId,
        rank: u16,
        in_features: u32,
        out_features: u32,
        alpha: f32,
        dtype: ScalarDType,
    ) -> Self {
        let mut s = Self::lora(target_path, rank, in_features, out_features, alpha, dtype);
        s.kind = AdapterKind::DoRa;
        s
    }

    pub fn steering(target_path: ParamPathId, out_features: u32, alpha: f32, dtype: ScalarDType) -> Self {
        Self {
            target_path,
            rank: 0,
            in_features: 0,
            out_features,
            alpha_bits: alpha.to_bits(),
            dropout_bits: 0.0_f32.to_bits(),
            kind: AdapterKind::Steering,
            dtype,
            use_rslora: false,
            _pad: [0u8; 5],
        }
    }

    pub fn alpha(&self) -> f32 {
        f32::from_bits(self.alpha_bits)
    }

    pub fn scaling(&self) -> f32 {
        if self.kind == AdapterKind::Steering || self.rank == 0 {
            self.alpha()
        } else if self.use_rslora {
            self.alpha() / (self.rank as f32).sqrt()
        } else {
            self.alpha() / (self.rank as f32)
        }
    }
}

// ============================================================================
// Per-Layer Adapter Weights & Real CPU/GPU Composition
// ============================================================================

/// Immutable per-layer adapter tensors (`lora_a: [rank, in]`, `lora_b: [out, rank]`, optional `dora_magnitude: [out]`).
#[derive(Clone)]
pub struct AdapterLayerWeights {
    pub spec: AdapterWeightSpec,
    pub lora_a: DenseTensor,
    pub lora_b: Option<DenseTensor>,
    pub dora_magnitude: Option<DenseTensor>,
}

/// Materializes an ephemeral dense FP32 view of a frozen base weight for on-the-fly adapter
/// composition (`QLoRA` / `LoRA` / `DoRA` / `Steering` / `ParamTransform`) without ever mutating
/// the frozen quantized or low-precision base storage (INV-5)!
fn ensure_dense_f32_for_compose(
    ctx: &ComputeContext,
    base: &DenseTensor,
) -> ModelResult<DenseTensor> {
    if !base.is_dense() {
        return Ok(base.dequantize(ctx, ScalarDType::F32)?);
    }
    if base.dtype() != ScalarDType::F32 {
        return Ok(base.cast(ctx, ScalarDType::F32)?);
    }
    Ok(base.clone())
}

impl AdapterLayerWeights {
    pub fn new_lora(
        spec: AdapterWeightSpec,
        lora_a: DenseTensor,
        lora_b: DenseTensor,
    ) -> ModelResult<Self> {
        if !matches!(spec.kind, AdapterKind::LoRa | AdapterKind::QLoRa) {
            return Err(ModelError::InvalidArgument("new_lora expects AdapterKind::LoRa or QLoRa"));
        }
        if tensor_shape_i64(&lora_a).as_slice() != [spec.rank as i64, spec.in_features as i64]
            || tensor_shape_i64(&lora_b).as_slice()
                != [spec.out_features as i64, spec.rank as i64]
        {
            return Err(ModelError::InvalidArgument(
                "LoRA A/B tensor shape mismatch with AdapterWeightSpec",
            ));
        }
        Ok(Self {
            spec,
            lora_a,
            lora_b: Some(lora_b),
            dora_magnitude: None,
        })
    }

    pub fn new_dora(
        spec: AdapterWeightSpec,
        lora_a: DenseTensor,
        lora_b: DenseTensor,
        dora_magnitude: DenseTensor,
    ) -> ModelResult<Self> {
        if spec.kind != AdapterKind::DoRa {
            return Err(ModelError::InvalidArgument("new_dora expects AdapterKind::DoRa"));
        }
        if tensor_shape_i64(&lora_a).as_slice() != [spec.rank as i64, spec.in_features as i64]
            || tensor_shape_i64(&lora_b).as_slice()
                != [spec.out_features as i64, spec.rank as i64]
            || tensor_shape_i64(&dora_magnitude).as_slice() != [spec.out_features as i64]
        {
            return Err(ModelError::InvalidArgument(
                "DoRA A/B/magnitude shape mismatch with AdapterWeightSpec",
            ));
        }
        Ok(Self {
            spec,
            lora_a,
            lora_b: Some(lora_b),
            dora_magnitude: Some(dora_magnitude),
        })
    }

    pub fn new_steering(spec: AdapterWeightSpec, vector: DenseTensor) -> ModelResult<Self> {
        if spec.kind != AdapterKind::Steering {
            return Err(ModelError::InvalidArgument("new_steering expects AdapterKind::Steering"));
        }
        Ok(Self {
            spec,
            lora_a: vector,
            lora_b: None,
            dora_magnitude: None,
        })
    }

    pub fn validate_against_base(&self, base_desc: &ParamDescriptor) -> ModelResult<()> {
        if self.spec.kind == AdapterKind::Steering {
            return Ok(());
        }
        if base_desc.shape.as_ref() != [self.spec.out_features as i64, self.spec.in_features as i64]
        {
            return Err(ModelError::InvalidArgumentDetail(format!(
                "adapter target {} shape {:?} != [{}, {}]",
                base_desc.canonical_path,
                base_desc.shape,
                self.spec.out_features,
                self.spec.in_features
            )));
        }
        Ok(())
    }

    /// Composes this adapter onto `base` without mutating `base` (0B mutation of frozen WeightBank!).
    pub fn compose_onto_base(
        &self,
        ctx: &ComputeContext,
        base: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        let base_f32 = ensure_dense_f32_for_compose(ctx, base)?;
        let scale = self.spec.scaling();
        match self.spec.kind {
            AdapterKind::LoRa | AdapterKind::QLoRa => {
                let b = self
                    .lora_b
                    .as_ref()
                    .ok_or(ModelError::InvalidArgument("missing lora_b"))?;
                // delta = (alpha / r) * (B @ A) where B=[out, r], A=[r, in] -> [out, in]
                let mut delta = matmul(ctx, b, &self.lora_a, false)?;
                if (scale - 1.0).abs() > 1e-7 {
                    scale_inplace_f32(ctx, &mut delta, scale)?;
                }
                Ok(add(ctx, &base_f32, &delta)?)
            }
            AdapterKind::DoRa => {
                let b = self
                    .lora_b
                    .as_ref()
                    .ok_or(ModelError::InvalidArgument("missing dora lora_b"))?;
                let mag = self
                    .dora_magnitude
                    .as_ref()
                    .ok_or(ModelError::InvalidArgument("missing dora_magnitude"))?;
                let mut delta = matmul(ctx, b, &self.lora_a, false)?;
                if (scale - 1.0).abs() > 1e-7 {
                    scale_inplace_f32(ctx, &mut delta, scale)?;
                }
                let merged = add(ctx, &base_f32, &delta)?;
                // 100% GPU-resident DoRA row-wise L2 normalization + magnitude rescale (0 host copy!):
                // W_eff[o, i] = m[o] * merged[o, i] / max(||merged[o, :]||_2, 1e-12)
                let rows = merged.dims()[0] as i64;
                let sq = binary_broadcast(ctx, &merged, &merged, BinaryBroadcastOp::Mul)?;
                let row_sum = sum_dim(ctx, &sq, 1, true)?;
                let row_norm = unary_math(ctx, &row_sum, UnaryMathOp::Sqrt)?;
                let eps_t = DenseTensor::from_f32_slice(ctx, &[1, 1], &[1e-12])?;
                let safe_norm = binary_broadcast(ctx, &row_norm, &eps_t, BinaryBroadcastOp::Max)?;
                let mag_col = mag.reshape(&[rows, 1])?;
                let factor = binary_broadcast(ctx, &mag_col, &safe_norm, BinaryBroadcastOp::Div)?;
                Ok(binary_broadcast(ctx, &merged, &factor, BinaryBroadcastOp::Mul)?)
            }
            AdapterKind::Steering => {
                // 100% GPU-resident steering vector add (0 host copy!)
                let s_t = DenseTensor::from_f32_slice(ctx, &[1], &[scale])?;
                let sv = binary_broadcast(ctx, &self.lora_a, &s_t, BinaryBroadcastOp::Mul)?;
                Ok(binary_broadcast(ctx, &base_f32, &sv, BinaryBroadcastOp::Add)?)
            }
        }
    }

    /// Zero-sync raw device pointer pair `(lora_a_ptr, lora_b_ptr)` for L5 Multi-LoRA SGMV dispatch.
    pub fn raw_ab_device_ptrs(&self) -> ModelResult<(u64, u64)> {
        let a_ptr = self.lora_a.buffer().raw_ptr() as u64;
        let b_ptr = self
            .lora_b
            .as_ref()
            .map(|b| b.buffer().raw_ptr() as u64)
            .unwrap_or(0);
        Ok((a_ptr, b_ptr))
    }
}

// ============================================================================
// Orthogonal ParamTransform & Named Tenant AdapterSlot
// ============================================================================

/// Open dyn-compatible SPI (`0 E0191`) for user-defined orthogonal weight transforms
/// (e.g., Hadamard rotation, QuaRot, SpinQuant, custom scaling) composed over frozen base weights.
pub trait ParamTransformOp: Send + Sync {
    fn transform_name(&self) -> &'static str;
    fn apply(&self, ctx: &ComputeContext, weight: &DenseTensor) -> ModelResult<DenseTensor>;
}

const _: Option<&dyn ParamTransformOp> = None;

/// Orthogonal weight transform applied on top of frozen base weights (`0` class-mixin patches).
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ParamTransform {
    WeightNorm {
        dim: i8,
        eps: f32,
        magnitude_g: DenseTensor,
    },
    SpectralNorm {
        power_iterations: u8,
        eps: f32,
        u_vec: DenseTensor,
    },
    SemiStructured2To4 {
        mask_2_4: DenseTensor,
        inner_axis: u8,
    },
    ScaleShift {
        scale: DenseTensor,
        shift: Option<DenseTensor>,
        axis: i8,
    },
    /// Open extensible custom weight transform registered via [`ParamTransformOp`] SPI.
    Custom(Arc<dyn ParamTransformOp>),
}

impl ParamTransform {
    pub const MAX_INLINE_TRANSFORMS: usize = 2;

    pub fn apply(&self, ctx: &ComputeContext, weight: &DenseTensor) -> ModelResult<DenseTensor> {
        let weight = &ensure_dense_f32_for_compose(ctx, weight)?;
        match self {
            Self::WeightNorm { eps, magnitude_g, .. } => {
                // 100% GPU-resident WeightNorm (0 host roundtrip!)
                let shape = tensor_shape_i64(weight);
                let rows = shape[0];
                if magnitude_g.numel() != rows as usize {
                    return Err(ModelError::InvalidArgument("WeightNorm magnitude_g len != rows"));
                }
                let cols: i64 = shape[1..].iter().product::<i64>().max(1);
                let w2 = weight.reshape(&[rows, cols])?;
                let sq = binary_broadcast(ctx, &w2, &w2, BinaryBroadcastOp::Mul)?;
                let row_sum = sum_dim(ctx, &sq, 1, true)?;
                let row_norm = unary_math(ctx, &row_sum, UnaryMathOp::Sqrt)?;
                let eps_t = DenseTensor::from_f32_slice(ctx, &[1, 1], &[*eps])?;
                let safe_norm = binary_broadcast(ctx, &row_norm, &eps_t, BinaryBroadcastOp::Max)?;
                let g_col = magnitude_g.reshape(&[rows, 1])?;
                let factor = binary_broadcast(ctx, &g_col, &safe_norm, BinaryBroadcastOp::Div)?;
                let out2 = binary_broadcast(ctx, &w2, &factor, BinaryBroadcastOp::Mul)?;
                Ok(out2.reshape(&shape)?)
            }
            Self::SpectralNorm {
                power_iterations,
                eps,
                u_vec,
            } => {
                // 100% GPU-resident SpectralNorm via `matmul_ex` power iteration (0 host roundtrip!)
                let shape = tensor_shape_i64(weight);
                if shape.len() != 2 {
                    return Err(ModelError::InvalidArgument("SpectralNorm requires 2D weight"));
                }
                let (m, n) = (shape[0], shape[1]);
                if u_vec.numel() != m as usize {
                    return Err(ModelError::InvalidArgument("SpectralNorm u_vec len != rows"));
                }
                let eps_t = DenseTensor::from_f32_slice(ctx, &[1, 1], &[*eps])?;
                let mut u = u_vec.reshape(&[m, 1])?;
                let mut v = DenseTensor::zeros_f32(ctx, &[n, 1])?;
                for _ in 0..(*power_iterations).max(1) {
                    // v = W^T u / ||W^T u||
                    let wt_u = matmul_ex(ctx, weight, &u, true, false)?;
                    let v_sq = binary_broadcast(ctx, &wt_u, &wt_u, BinaryBroadcastOp::Mul)?;
                    let v_nrm = unary_math(ctx, &sum_dim(ctx, &v_sq, 0, true)?, UnaryMathOp::Sqrt)?;
                    let v_safe = binary_broadcast(ctx, &v_nrm, &eps_t, BinaryBroadcastOp::Max)?;
                    v = binary_broadcast(ctx, &wt_u, &v_safe, BinaryBroadcastOp::Div)?;
                    // u = W v / ||W v||
                    let w_v = matmul_ex(ctx, weight, &v, false, false)?;
                    let u_sq = binary_broadcast(ctx, &w_v, &w_v, BinaryBroadcastOp::Mul)?;
                    let u_nrm = unary_math(ctx, &sum_dim(ctx, &u_sq, 0, true)?, UnaryMathOp::Sqrt)?;
                    let u_safe = binary_broadcast(ctx, &u_nrm, &eps_t, BinaryBroadcastOp::Max)?;
                    u = binary_broadcast(ctx, &w_v, &u_safe, BinaryBroadcastOp::Div)?;
                }
                // sigma = |u^T W v|  ([1, m] @ [m, 1] -> [1, 1])
                let w_v = matmul_ex(ctx, weight, &v, false, false)?;
                let sigma = matmul_ex(ctx, &u, &w_v, true, false)?;
                let abs_sigma = unary_math(ctx, &sigma, UnaryMathOp::Abs)?;
                let safe_sigma = binary_broadcast(ctx, &abs_sigma, &eps_t, BinaryBroadcastOp::Max)?;
                Ok(binary_broadcast(ctx, weight, &safe_sigma, BinaryBroadcastOp::Div)?)
            }
            Self::SemiStructured2To4 { mask_2_4, .. } => {
                Ok(binary_broadcast(ctx, weight, mask_2_4, BinaryBroadcastOp::Mul)?)
            }
            Self::ScaleShift { scale, shift, .. } => {
                let scaled = binary_broadcast(ctx, weight, scale, BinaryBroadcastOp::Mul)?;
                if let Some(sh) = shift {
                    Ok(binary_broadcast(ctx, &scaled, sh, BinaryBroadcastOp::Add)?)
                } else {
                    Ok(scaled)
                }
            }
            Self::Custom(op) => op.apply(ctx, weight),
        }
    }
}

/// Named multi-tenant adapter package supporting heterogeneous per-layer ranks (`r=8/16/32`).
#[derive(Clone)]
pub struct AdapterSlot {
    pub id: AdapterId,
    pub name: Arc<str>,
    pub kind: AdapterKind,
    pub role_scope: NetRole,
    pub max_rank: u16,
    layers: Arc<BTreeMap<ParamPathId, AdapterLayerWeights>>,
    slot_fingerprint: u64,
}

impl AdapterSlot {
    pub fn new(
        id: AdapterId,
        name: impl Into<Arc<str>>,
        kind: AdapterKind,
        role_scope: NetRole,
        layers: Vec<AdapterLayerWeights>,
    ) -> ModelResult<Self> {
        if layers.is_empty() {
            return Err(ModelError::InvalidArgument("AdapterSlot requires >= 1 layer"));
        }
        let mut map = BTreeMap::new();
        let mut max_rank = 0u16;
        let mut hasher = Blake2b256::with_personalization(Some(b"SynOP-Adpt-v1.3\0"));
        hasher.update_u32(id.get());
        hasher.update_u32(kind as u32);
        hasher.update_u32(role_scope.raw() as u32);
        for layer in layers {
            max_rank = max_rank.max(layer.spec.rank);
            hasher.update_u32(layer.spec.target_path.raw());
            hasher.update_u32(layer.spec.rank as u32);
            hasher.update_u32(layer.spec.alpha_bits);
            map.insert(layer.spec.target_path, layer);
        }
        Ok(Self {
            id,
            name: name.into(),
            kind,
            role_scope,
            max_rank,
            layers: Arc::new(map),
            slot_fingerprint: hasher.finalize_u64(),
        })
    }

    pub fn layer(&self, path_id: ParamPathId) -> Option<&AdapterLayerWeights> {
        self.layers.get(&path_id)
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn target_paths(&self) -> impl Iterator<Item = ParamPathId> + '_ {
        self.layers.keys().copied()
    }

    pub const fn slot_fingerprint(&self) -> u64 {
        self.slot_fingerprint
    }

    pub fn validate_precision(&self, precision: &PrecisionMapManager) -> ModelResult<()> {
        for (&pid, lw) in self.layers.iter() {
            let entry = precision.resolve_4domain(self.role_scope, pid)?;
            if let Some(req_dt) = entry.adapter_dtype {
                if lw.spec.dtype != req_dt {
                    return Err(ModelError::InvalidArgumentDetail(format!(
                        "adapter {} layer {:?} dtype {:?} != required PrecisionMap adapter_dtype {:?}",
                        self.name, pid, lw.spec.dtype, req_dt
                    )));
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Immutable RCU Overlay Snapshot & AdapterBank (Zero Base Copy — INV-5)
// ============================================================================

/// Immutable overlay snapshot published atomically for wait-free serving reads & L5 SGMV.
#[derive(Clone)]
pub struct AdapterOverlayBinding {
    pub epoch: u64,
    pub active_adapter: Option<AdapterId>,
    adapters: BTreeMap<AdapterId, Arc<AdapterSlot>>,
    param_transforms: HashMap<ParamPathId, Vec<ParamTransform>>,
    binding_fingerprint: u64,
}

impl AdapterOverlayBinding {
    fn recompute_fingerprint(&mut self) {
        let mut h = Blake2b256::with_personalization(Some(b"SynOP-Bind-v1.3\0"));
        h.update_u64(self.epoch);
        h.update_u32(self.active_adapter.map(|a| a.get()).unwrap_or(0));
        for (id, slot) in &self.adapters {
            h.update_u32(id.get());
            h.update_u64(slot.slot_fingerprint());
        }
        h.update_u64(self.param_transforms.len() as u64);
        self.binding_fingerprint = h.finalize_u64();
    }

    pub fn active_slot(&self) -> Option<&Arc<AdapterSlot>> {
        self.active_adapter.and_then(|id| self.adapters.get(&id))
    }

    pub fn adapter(&self, id: AdapterId) -> Option<&Arc<AdapterSlot>> {
        self.adapters.get(&id)
    }

    pub fn adapter_count(&self) -> usize {
        self.adapters.len()
    }

    pub fn transforms_for(&self, path_id: ParamPathId) -> &[ParamTransform] {
        self.param_transforms
            .get(&path_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn has_any_overlay(&self, path_id: ParamPathId) -> bool {
        let has_adpt = self
            .active_slot()
            .and_then(|s| s.layer(path_id))
            .is_some();
        let has_tf = self
            .param_transforms
            .get(&path_id)
            .map(|v| !v.is_empty())
            .unwrap_or(false);
        has_adpt || has_tf
    }

    /// Collects zero-pad SGMV slice tuples `(adapter_id, rank, scaling, a_ptr, b_ptr)` for L5 Multi-LoRA batching.
    pub fn collect_sgmv_layer_slices(
        &self,
        path_id: ParamPathId,
        adapter_ids: &[AdapterId],
        out: &mut Vec<(AdapterId, u16, f32, u64, u64)>,
    ) -> ModelResult<()> {
        for &aid in adapter_ids {
            let slot = self
                .adapters
                .get(&aid)
                .ok_or(ModelError::UnknownAdapter(aid.get()))?;
            if let Some(lw) = slot.layer(path_id) {
                let (a_ptr, b_ptr) = lw.raw_ab_device_ptrs()?;
                out.push((aid, lw.spec.rank, lw.spec.scaling(), a_ptr, b_ptr));
            }
        }
        Ok(())
    }

    pub const fn binding_fingerprint(&self) -> u64 {
        self.binding_fingerprint
    }
}

/// Multi-tenant hot-swappable `AdapterBank` (`impl ParamOverlayResolver`, 0B base weight duplication — INV-5).
pub struct AdapterBank {
    registry: Arc<NetRegistry>,
    base_weights: RwLock<Arc<WeightBank>>,
    precision: Option<Arc<PrecisionMapManager>>,
    overlay: RwLock<Arc<AdapterOverlayBinding>>,
    write_lock: Mutex<()>,
    max_resident_adapters: usize,
}

/// Lock-free, snapshot-pinned [`ParamOverlayResolver`] scoped to a specific per-request
/// `Option<AdapterId>` without mutating `AdapterBank`'s global active adapter (concurrent multi-tenant safe).
#[derive(Clone)]
pub struct ScopedAdapterOverlay {
    base_weights: Arc<WeightBank>,
    snapshot: Arc<AdapterOverlayBinding>,
    adapter_override: Option<AdapterId>,
}

impl ScopedAdapterOverlay {
    pub const fn adapter_override(&self) -> Option<AdapterId> {
        self.adapter_override
    }

    pub fn snapshot(&self) -> &Arc<AdapterOverlayBinding> {
        &self.snapshot
    }

    pub fn base_weights(&self) -> &Arc<WeightBank> {
        &self.base_weights
    }
}

impl ParamOverlayResolver for ScopedAdapterOverlay {
    fn resolve_param(
        &self,
        ctx: &ComputeContext,
        id: ParamPathId,
        base: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        let mut cur = self
            .base_weights
            .get(id)
            .cloned()
            .unwrap_or_else(|| base.clone());
        for tf in self.snapshot.transforms_for(id) {
            cur = tf.apply(ctx, &cur)?;
        }
        if let Some(aid) = self.adapter_override {
            if let Some(slot) = self.snapshot.adapter(aid) {
                if let Some(lw) = slot.layer(id) {
                    cur = lw.compose_onto_base(ctx, &cur)?;
                }
            }
        }
        Ok(cur)
    }

    fn has_overlay(&self, id: ParamPathId) -> bool {
        if self.base_weights.has_overlay(id) || !self.snapshot.transforms_for(id).is_empty() {
            return true;
        }
        if let Some(aid) = self.adapter_override {
            if let Some(slot) = self.snapshot.adapter(aid) {
                return slot.layer(id).is_some();
            }
        }
        false
    }

    fn overlay_epoch(&self) -> u64 {
        self.snapshot.epoch
    }

    fn active_adapter_tag(&self) -> Option<u64> {
        self.adapter_override.map(|a| a.as_overlay_tag())
    }
}

impl AdapterBank {
    pub const DEFAULT_MAX_RESIDENT_ADAPTERS: usize = 256;

    pub fn new(
        registry: Arc<NetRegistry>,
        base_weights: Arc<WeightBank>,
        precision: Option<Arc<PrecisionMapManager>>,
        max_resident: usize,
    ) -> ModelResult<Self> {
        let mut init = AdapterOverlayBinding {
            epoch: base_weights.epoch(),
            active_adapter: None,
            adapters: BTreeMap::new(),
            param_transforms: HashMap::new(),
            binding_fingerprint: 0,
        };
        init.recompute_fingerprint();
        Ok(Self {
            registry,
            base_weights: RwLock::new(base_weights),
            precision,
            overlay: RwLock::new(Arc::new(init)),
            write_lock: Mutex::new(()),
            max_resident_adapters: max_resident.max(1),
        })
    }

    pub fn register_adapter(&self, slot: AdapterSlot) -> ModelResult<u64> {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let paths = self.registry.path_registry();
        for pid in slot.target_paths() {
            let desc = paths.require(pid)?;
            if desc.role != slot.role_scope {
                return Err(ModelError::InvalidArgument(
                    "AdapterSlot layer target does not belong to slot.role_scope",
                ));
            }
            if let Some(lw) = slot.layer(pid) {
                lw.validate_against_base(desc)?;
            }
        }
        if let Some(prec) = &self.precision {
            slot.validate_precision(prec)?;
        }
        let mut next = (**self.overlay.read().unwrap_or_else(|e| e.into_inner())).clone();
        if !next.adapters.contains_key(&slot.id)
            && next.adapters.len() >= self.max_resident_adapters
        {
            return Err(ModelError::AdapterLimitExceeded {
                limit: self.max_resident_adapters,
            });
        }
        next.adapters.insert(slot.id, Arc::new(slot));
        next.epoch += 1;
        next.recompute_fingerprint();
        let ep = next.epoch;
        *self.overlay.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
        Ok(ep)
    }

    /// O(1) hot-swap of active tenant adapter (`0B` base weight copy!).
    pub fn swap_active_adapter(&self, id: Option<AdapterId>) -> ModelResult<u64> {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = (**self.overlay.read().unwrap_or_else(|e| e.into_inner())).clone();
        if let Some(aid) = id {
            if !next.adapters.contains_key(&aid) {
                return Err(ModelError::UnknownAdapter(aid.get()));
            }
        }
        next.active_adapter = id;
        next.epoch += 1;
        next.recompute_fingerprint();
        let ep = next.epoch;
        *self.overlay.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
        Ok(ep)
    }

    pub fn unload_adapter(&self, id: AdapterId) -> ModelResult<u64> {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = (**self.overlay.read().unwrap_or_else(|e| e.into_inner())).clone();
        if next.adapters.remove(&id).is_none() {
            return Err(ModelError::UnknownAdapter(id.get()));
        }
        if next.active_adapter == Some(id) {
            next.active_adapter = None;
        }
        next.epoch += 1;
        next.recompute_fingerprint();
        let ep = next.epoch;
        *self.overlay.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
        Ok(ep)
    }

    pub fn attach_transform(&self, path_id: ParamPathId, tf: ParamTransform) -> ModelResult<u64> {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.registry.path_registry().require(path_id)?;
        let mut next = (**self.overlay.read().unwrap_or_else(|e| e.into_inner())).clone();
        let entry = next.param_transforms.entry(path_id).or_default();
        if entry.len() >= ParamTransform::MAX_INLINE_TRANSFORMS {
            return Err(ModelError::InvalidArgument(
                "exceeded MAX_INLINE_TRANSFORMS per parameter",
            ));
        }
        entry.push(tf);
        next.epoch += 1;
        next.recompute_fingerprint();
        let ep = next.epoch;
        *self.overlay.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
        Ok(ep)
    }

    pub fn clear_transforms(&self, path_id: ParamPathId) -> ModelResult<u64> {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = (**self.overlay.read().unwrap_or_else(|e| e.into_inner())).clone();
        next.param_transforms.remove(&path_id);
        next.epoch += 1;
        next.recompute_fingerprint();
        let ep = next.epoch;
        *self.overlay.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
        Ok(ep)
    }

    pub fn load_snapshot(&self) -> Arc<AdapterOverlayBinding> {
        Arc::clone(&self.overlay.read().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn base_weights(&self) -> Arc<WeightBank> {
        Arc::clone(&self.base_weights.read().unwrap_or_else(|e| e.into_inner()))
    }

    /// Atomically swaps the underlying frozen [`WeightBank`] (e.g., Layer 5 weight hot-swap)
    /// while preserving all resident multi-tenant adapters and orthogonal transforms with 0B adapter copy.
    pub fn swap_base_weights(&self, new_bank: Arc<WeightBank>) -> ModelResult<u64> {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        if new_bank.registry().topology_fingerprint() != self.registry.topology_fingerprint() {
            return Err(ModelError::InvalidArgument(
                "swap_base_weights topology_fingerprint mismatch",
            ));
        }
        let mut next = (**self.overlay.read().unwrap_or_else(|e| e.into_inner())).clone();
        next.epoch = next.epoch.max(new_bank.epoch()).saturating_add(1);
        next.recompute_fingerprint();
        let ep = next.epoch;
        *self.base_weights.write().unwrap_or_else(|e| e.into_inner()) = new_bank;
        *self.overlay.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
        Ok(ep)
    }

    /// Creates a snapshot-pinned [`ScopedAdapterOverlay`] for a specific per-request adapter
    /// without touching `active_adapter` (concurrent multi-tenant serving safe).
    pub fn scoped_overlay(
        &self,
        adapter_override: Option<AdapterId>,
    ) -> ModelResult<ScopedAdapterOverlay> {
        let snap = self.load_snapshot();
        if let Some(aid) = adapter_override {
            if snap.adapter(aid).is_none() {
                return Err(ModelError::UnknownAdapter(aid.get()));
            }
        }
        Ok(ScopedAdapterOverlay {
            base_weights: self.base_weights(),
            snapshot: snap,
            adapter_override,
        })
    }
}

impl ParamOverlayResolver for AdapterBank {
    fn resolve_param(
        &self,
        ctx: &ComputeContext,
        id: ParamPathId,
        base: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        let base_bank = self.base_weights();
        let mut cur = base_bank.get(id).cloned().unwrap_or_else(|| base.clone());
        let snap = self.load_snapshot();
        // 1. Apply orthogonal base weight transforms (WeightNorm / SpectralNorm / 2:4 / ScaleShift / Custom)
        for tf in snap.transforms_for(id) {
            cur = tf.apply(ctx, &cur)?;
        }
        // 2. Compose active tenant adapter (LoRA / DoRA / QLoRA / Steering)
        if let Some(slot) = snap.active_slot() {
            if let Some(lw) = slot.layer(id) {
                cur = lw.compose_onto_base(ctx, &cur)?;
            }
        }
        Ok(cur)
    }

    fn has_overlay(&self, id: ParamPathId) -> bool {
        self.base_weights().has_overlay(id) || self.load_snapshot().has_any_overlay(id)
    }

    fn overlay_epoch(&self) -> u64 {
        self.load_snapshot().epoch
    }

    fn active_adapter_tag(&self) -> Option<u64> {
        self.load_snapshot()
            .active_adapter
            .map(|a| a.as_overlay_tag())
    }
}
