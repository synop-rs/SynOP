//! Class 158 — `crates/synop-model/src/precision.rs`:
//! Unified 4-Domain 64B `PathPrecisionEntry` SSOT (Weights + Activations + KV/SDPA + Adapters),
//! 14-Variant `QuantRecipePreset`, R6 Grad-Disconnect Gate, GATE-07 FP32 Coord Pin &
//! Downward `QuantFeedbackReport` Ingestion (0 TLS `autocast`, 0 global `sdpa_kernel`).

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use synop_dtype::{AccumulationPolicyTable, CustomQuantId, QuantScheme, ScalarDType, StorageFormat};
use synop_inspect::QuantRecommendationReport;

use crate::topology::{
    ModelError, ModelResult, NetRegistry, NetRole, ParamDescriptor, ParamPathId, PathGlobMatcher,
};

// ============================================================================
// Fixed-Layout POD Precision Value Types (Exact Byte Locks)
// ============================================================================

/// 1B SDPA / KV-cache descale granularity.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttnDescaleGranularity {
    None = 0,
    PerTensor = 1,
    PerLayer = 2,
    PerHead = 3,
    PerToken = 4,
    PerPage = 5,
    PerHeadAndPage = 6,
}

/// 1B quantization scaling mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalingType {
    None = 0,
    PerTensor = 1,
    PerChannel = 2,
    Block1x128 = 3,
    OcpMicroscaling32 = 4,
    Nvfp4TwoLevel16 = 5,
    DelayedAmax = 6,
}

/// 4B QAT / non-smooth surrogate gradient kind.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurrogateKind {
    None = 0,
    StraightThrough = 1,
    ClampedSte = 2,
    FastSigmoid = 3,
    Atan = 4,
    PiecewiseLinear = 5,
    BitNetSte = 6,
}

/// 20B activation & compute precision scope (Domain #2: Activations & Accumulators).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrecisionScope {
    pub forward_dtype: ScalarDType,
    pub backward_dtype: ScalarDType,
    pub accum_dtype: ScalarDType,
    pub norm_accum_dtype: ScalarDType,
    pub softmax_accum_dtype: ScalarDType,
    pub residual_dtype: ScalarDType,
    pub allow_tf32: bool,
    pub allow_fp8_gemm: bool,
    pub flags: u16,
    pub _pad: [u8; 10],
}

impl PrecisionScope {
    pub const FP32_STRICT: Self = Self {
        forward_dtype: ScalarDType::F32,
        backward_dtype: ScalarDType::F32,
        accum_dtype: ScalarDType::F32,
        norm_accum_dtype: ScalarDType::F32,
        softmax_accum_dtype: ScalarDType::F32,
        residual_dtype: ScalarDType::F32,
        allow_tf32: false,
        allow_fp8_gemm: false,
        flags: 0,
        _pad: [0u8; 10],
    };

    pub const MIXED_BF16: Self = Self {
        forward_dtype: ScalarDType::BF16,
        backward_dtype: ScalarDType::BF16,
        accum_dtype: ScalarDType::F32,
        norm_accum_dtype: ScalarDType::F32,
        softmax_accum_dtype: ScalarDType::F32,
        residual_dtype: ScalarDType::BF16,
        allow_tf32: true,
        allow_fp8_gemm: false,
        flags: 0,
        _pad: [0u8; 10],
    };

    pub const MIXED_FP16: Self = Self {
        forward_dtype: ScalarDType::F16,
        backward_dtype: ScalarDType::F16,
        accum_dtype: ScalarDType::F32,
        norm_accum_dtype: ScalarDType::F32,
        softmax_accum_dtype: ScalarDType::F32,
        residual_dtype: ScalarDType::F16,
        allow_tf32: true,
        allow_fp8_gemm: false,
        flags: 0,
        _pad: [0u8; 10],
    };

    pub const FP8_E4M3_MIXED: Self = Self {
        forward_dtype: ScalarDType::F8E4M3FN,
        backward_dtype: ScalarDType::F8E5M2,
        accum_dtype: ScalarDType::F32,
        norm_accum_dtype: ScalarDType::F32,
        softmax_accum_dtype: ScalarDType::F32,
        residual_dtype: ScalarDType::BF16,
        allow_tf32: true,
        allow_fp8_gemm: true,
        flags: 0,
        _pad: [0u8; 10],
    };

    /// Derives a [`PrecisionScope`] directly from Layer 0's SSOT [`AccumulationPolicyTable`]
    /// (zero drift across `F64`, `F32`, `BF16`, `F16`, `FP8`, and `F128`!).
    pub const fn from_layer0_policy(forward_dtype: ScalarDType) -> Self {
        let gemm_accum = AccumulationPolicyTable::default_gemm_accum(forward_dtype);
        let red_accum = AccumulationPolicyTable::default_reduce_accum(forward_dtype);
        let is_fp8 = forward_dtype.is_float8();
        let residual = if is_fp8 {
            ScalarDType::BF16
        } else {
            forward_dtype
        };
        let bwd = if matches!(forward_dtype, ScalarDType::F8E4M3FN) {
            ScalarDType::F8E5M2
        } else {
            forward_dtype
        };
        Self {
            forward_dtype,
            backward_dtype: bwd,
            accum_dtype: gemm_accum,
            norm_accum_dtype: red_accum,
            softmax_accum_dtype: red_accum,
            residual_dtype: residual,
            allow_tf32: matches!(forward_dtype, ScalarDType::BF16 | ScalarDType::F16 | ScalarDType::F8E4M3FN),
            allow_fp8_gemm: is_fp8,
            flags: 0,
            _pad: [0u8; 10],
        }
    }
}

/// Class 158 `KvCachePrecisionSpec`: `#[repr(C)]`, **EXACT 12B**, `align(2)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvCachePrecisionSpec {
    pub k_dtype: ScalarDType,
    pub v_dtype: ScalarDType,
    pub scale_dtype: ScalarDType,
    pub descale_granularity: AttnDescaleGranularity,
    pub k_scaling: ScalingType,
    pub v_scaling: ScalingType,
    pub allow_fp8_qk_gemm: bool,
    pub force_fp32_softmax_lse: bool,
    pub quant_group_size: u16,
    pub _pad: [u8; 2],
}

impl KvCachePrecisionSpec {
    pub const BF16_DENSE: Self = Self {
        k_dtype: ScalarDType::BF16,
        v_dtype: ScalarDType::BF16,
        scale_dtype: ScalarDType::F32,
        descale_granularity: AttnDescaleGranularity::None,
        k_scaling: ScalingType::None,
        v_scaling: ScalingType::None,
        allow_fp8_qk_gemm: false,
        force_fp32_softmax_lse: true,
        quant_group_size: 0,
        _pad: [0u8; 2],
    };

    pub const FP8_E4M3_PER_HEAD: Self = Self {
        k_dtype: ScalarDType::F8E4M3FN,
        v_dtype: ScalarDType::F8E4M3FN,
        scale_dtype: ScalarDType::F32,
        descale_granularity: AttnDescaleGranularity::PerHead,
        k_scaling: ScalingType::PerChannel,
        v_scaling: ScalingType::PerChannel,
        allow_fp8_qk_gemm: true,
        force_fp32_softmax_lse: true,
        quant_group_size: 128,
        _pad: [0u8; 2],
    };

    pub fn validate(&self) -> ModelResult<()> {
        if !self.force_fp32_softmax_lse {
            return Err(ModelError::InvalidArgument(
                "KvCachePrecisionSpec requires force_fp32_softmax_lse == true for numerical stability",
            ));
        }
        Ok(())
    }
}

/// Class 158 `QatStePolicy`: `#[repr(C)]`, **EXACT 8B**, `align(4)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QatStePolicy {
    pub surrogate: SurrogateKind,
    pub mode: u8,
    pub stochastic_bwd_rounding: bool,
    pub clamp_grad_outside_range: bool,
    pub _pad: u8,
}

impl QatStePolicy {
    pub const MODE_WEIGHT_ONLY_STE: u8 = 0;
    pub const MODE_DUAL_AXIS_STE: u8 = 1;
    pub const MODE_MX_MICROSCALING_STE: u8 = 2;
    pub const MODE_NVFP4_TWO_LEVEL_STE: u8 = 3;
    pub const MODE_BITNET_158_STE: u8 = 4;

    pub const NONE: Self = Self {
        surrogate: SurrogateKind::None,
        mode: 0,
        stochastic_bwd_rounding: false,
        clamp_grad_outside_range: false,
        _pad: 0,
    };

    pub const fn weight_only_ste(clamp: bool) -> Self {
        Self {
            surrogate: SurrogateKind::StraightThrough,
            mode: Self::MODE_WEIGHT_ONLY_STE,
            stochastic_bwd_rounding: false,
            clamp_grad_outside_range: clamp,
            _pad: 0,
        }
    }
}

/// Class 158 `PathPrecisionEntry`: `#[repr(C)]`, **EXACT 64B (1x cache line)**, `align(4)`, 0-pad.
/// Unified 4-Domain SSOT: Weights + Activations + KV/SDPA + Adapters.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PathPrecisionEntry {
    pub weight_format: StorageFormat,
    pub activation_scope: PrecisionScope,
    pub kv_cache_spec: KvCachePrecisionSpec,
    pub qat_ste: QatStePolicy,
    pub quant_group_size: u32,
    pub role: NetRole,
    pub adapter_dtype: Option<ScalarDType>,
    pub has_kv_cache_spec: bool,
    pub has_qat_ste: bool,
    pub fp32_coord_pinned: bool,
    pub weight_scaling: Option<ScalingType>,
    pub activation_scaling: Option<ScalingType>,
    pub flags: u32,
}

/// Class 158 `PrecisionUpdateReceipt`: `#[repr(C)]` Pure C99 POD, **EXACT 32B**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrecisionUpdateReceipt {
    pub prev_guard_epoch: u64,
    pub new_guard_epoch: u64,
    pub feedback_fingerprint: u64,
    pub updated_param_count: u32,
    pub pinned_coord_preserved: u16,
    pub role_raw: u16,
}

const _: () = {
    assert!(core::mem::size_of::<PrecisionScope>() == 20);
    assert!(core::mem::align_of::<PrecisionScope>() == 2);
    assert!(core::mem::size_of::<KvCachePrecisionSpec>() == 12);
    assert!(core::mem::align_of::<KvCachePrecisionSpec>() == 2);
    assert!(core::mem::size_of::<QatStePolicy>() == 8);
    assert!(core::mem::align_of::<QatStePolicy>() == 4);
    assert!(core::mem::size_of::<PathPrecisionEntry>() == 64);
    assert!(core::mem::align_of::<PathPrecisionEntry>() == 4);
    assert!(core::mem::size_of::<PrecisionUpdateReceipt>() == 32);
    assert!(core::mem::align_of::<PrecisionUpdateReceipt>() == 8);
};

impl PathPrecisionEntry {
    pub const FLAG_FAST_ACCUM: u32 = 1 << 0;
    pub const FLAG_TWO_LEVEL: u32 = 1 << 1;
    pub const FLAG_DELAYED_AMAX: u32 = 1 << 2;
    pub const FLAG_FROM_FEEDBACK: u32 = 1 << 3;
    pub const FLAG_DEFORM_PIN: u32 = 1 << 4;

    pub const fn kv_cache_spec_opt(&self) -> Option<KvCachePrecisionSpec> {
        if self.has_kv_cache_spec {
            Some(self.kv_cache_spec)
        } else {
            None
        }
    }

    /// Constructs a 4-domain [`PathPrecisionEntry`] targeting an open Layer 0 [`CustomQuantId`]
    /// (registered in `synop_dtype::CustomQuantRegistry`), honoring R6 grad-disconnect & GATE-07 pins.
    pub fn custom_quant(
        custom_id: CustomQuantId,
        role: NetRole,
        group_size: u32,
        activation_scope: PrecisionScope,
        qat_ste: Option<QatStePolicy>,
        adapter_dtype: Option<ScalarDType>,
        kv_cache_spec: Option<KvCachePrecisionSpec>,
    ) -> ModelResult<Self> {
        if let Some(kv) = kv_cache_spec {
            kv.validate()?;
        }
        Ok(Self {
            weight_format: StorageFormat::CustomQuant(custom_id),
            activation_scope,
            kv_cache_spec: kv_cache_spec.unwrap_or(KvCachePrecisionSpec::BF16_DENSE),
            qat_ste: qat_ste.unwrap_or(QatStePolicy::NONE),
            quant_group_size: group_size,
            role,
            adapter_dtype,
            has_kv_cache_spec: kv_cache_spec.is_some(),
            has_qat_ste: qat_ste.is_some(),
            fp32_coord_pinned: false,
            weight_scaling: Some(ScalingType::PerChannel),
            activation_scaling: None,
            flags: 0,
        })
    }

    pub const fn qat_ste_opt(&self) -> Option<QatStePolicy> {
        if self.has_qat_ste {
            Some(self.qat_ste)
        } else {
            None
        }
    }

    /// R6 Hard Grad-Disconnect Gate: training (`requires_grad == true`) on discrete block-quantized
    /// or sub-byte weights is FORBIDDEN unless an explicit `QatStePolicy` is configured!
    pub fn validate_grad_contract(&self, path: &str, requires_grad: bool) -> ModelResult<()> {
        if !requires_grad {
            return Ok(());
        }
        let is_discrete_quant = matches!(
            self.weight_format,
            StorageFormat::BlockQuantized(_)
                | StorageFormat::CustomQuant(_)
                | StorageFormat::PackedSubByte(_)
                | StorageFormat::BitPacked1
        ) || matches!(
            self.weight_format,
            StorageFormat::Dense(dt) if dt.is_integer() || dt.is_quantized_affine()
        );
        if is_discrete_quant && !self.has_qat_ste {
            return Err(ModelError::GradContractViolation {
                path: path.to_string(),
                detail: format!(
                    "R6 violation: trainable param with discrete format {:?} requires explicit QatStePolicy",
                    self.weight_format
                ),
            });
        }
        Ok(())
    }

    /// GATE-07 Hard Coordinate Pin: 3D/E(3)/Deformable `offset_proj` paths MUST stay Dense(F32).
    pub fn validate_coord_pin(&self, desc: &ParamDescriptor) -> ModelResult<()> {
        if (self.fp32_coord_pinned || desc.requires_fp32_coord)
            && self.weight_format != StorageFormat::Dense(ScalarDType::F32)
        {
            return Err(ModelError::Fp32CoordPinViolation {
                path: desc.canonical_path.to_string(),
                format: self.weight_format,
            });
        }
        Ok(())
    }
}

/// 14 curated precision recipes (1B Pure C99 POD) spanning FP32, BF16/FP16, FP8, OCP MXFP4/8,
/// NVIDIA NVFP4, GGUF Q4_K/Q8_0, AWQ/GPTQ, NF4, and BitNet 1.58.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantRecipePreset {
    Fp32Strict = 0,
    MixedBf16 = 1,
    MixedFp16 = 2,
    Fp8DelayedE4M3 = 3,
    Fp8Blockwise1x128 = 4,
    OcpMxfp8E4M3 = 5,
    OcpMxfp4E2M1 = 6,
    Nvfp4TwoLevel = 7,
    GgufQ4KWeightOnly = 8,
    GgufQ8_0WeightOnly = 9,
    AwqInt4Group128 = 10,
    GptqInt4Group128 = 11,
    Nf4DoubleQuant = 12,
    BitNet158Ternary = 13,
}

impl QuantRecipePreset {
    pub fn into_entry(
        self,
        role: NetRole,
        qat_ste: Option<QatStePolicy>,
        adapter_dtype: Option<ScalarDType>,
        kv_cache_spec: Option<KvCachePrecisionSpec>,
    ) -> ModelResult<PathPrecisionEntry> {
        if let Some(kv) = kv_cache_spec {
            kv.validate()?;
        }
        let (wf, act, gs, ws, as_, flags) = match self {
            Self::Fp32Strict => (
                StorageFormat::Dense(ScalarDType::F32),
                PrecisionScope::FP32_STRICT,
                0,
                None,
                None,
                0,
            ),
            Self::MixedBf16 => (
                StorageFormat::Dense(ScalarDType::BF16),
                PrecisionScope::MIXED_BF16,
                0,
                None,
                None,
                0,
            ),
            Self::MixedFp16 => (
                StorageFormat::Dense(ScalarDType::F16),
                PrecisionScope::MIXED_FP16,
                0,
                None,
                None,
                0,
            ),
            Self::Fp8DelayedE4M3 => (
                StorageFormat::Dense(ScalarDType::F8E4M3FN),
                PrecisionScope::FP8_E4M3_MIXED,
                0,
                Some(ScalingType::DelayedAmax),
                Some(ScalingType::DelayedAmax),
                PathPrecisionEntry::FLAG_DELAYED_AMAX | PathPrecisionEntry::FLAG_FAST_ACCUM,
            ),
            Self::Fp8Blockwise1x128 => (
                StorageFormat::Dense(ScalarDType::F8E4M3FN),
                PrecisionScope::FP8_E4M3_MIXED,
                128,
                Some(ScalingType::Block1x128),
                Some(ScalingType::Block1x128),
                PathPrecisionEntry::FLAG_FAST_ACCUM,
            ),
            Self::OcpMxfp8E4M3 => (
                StorageFormat::BlockQuantized(QuantScheme::Mxfp8E4M3),
                PrecisionScope::FP8_E4M3_MIXED,
                32,
                Some(ScalingType::OcpMicroscaling32),
                Some(ScalingType::OcpMicroscaling32),
                0,
            ),
            Self::OcpMxfp4E2M1 => (
                StorageFormat::BlockQuantized(QuantScheme::Mxfp4E2M1),
                PrecisionScope::MIXED_BF16,
                32,
                Some(ScalingType::OcpMicroscaling32),
                None,
                0,
            ),
            Self::Nvfp4TwoLevel => (
                StorageFormat::BlockQuantized(QuantScheme::Nvfp4E2M1),
                PrecisionScope::MIXED_BF16,
                16,
                Some(ScalingType::Nvfp4TwoLevel16),
                None,
                PathPrecisionEntry::FLAG_TWO_LEVEL,
            ),
            Self::GgufQ4KWeightOnly => (
                StorageFormat::BlockQuantized(QuantScheme::GgufQ4_K),
                PrecisionScope::MIXED_BF16,
                256,
                Some(ScalingType::PerChannel),
                None,
                0,
            ),
            Self::GgufQ8_0WeightOnly => (
                StorageFormat::BlockQuantized(QuantScheme::GgufQ8_0),
                PrecisionScope::MIXED_BF16,
                32,
                Some(ScalingType::PerChannel),
                None,
                0,
            ),
            Self::AwqInt4Group128 => (
                StorageFormat::BlockQuantized(QuantScheme::AwqInt4),
                PrecisionScope::MIXED_FP16,
                128,
                Some(ScalingType::PerChannel),
                None,
                0,
            ),
            Self::GptqInt4Group128 => (
                StorageFormat::BlockQuantized(QuantScheme::GptqInt4),
                PrecisionScope::MIXED_FP16,
                128,
                Some(ScalingType::PerChannel),
                None,
                0,
            ),
            Self::Nf4DoubleQuant => (
                StorageFormat::BlockQuantized(QuantScheme::Nf4),
                PrecisionScope::MIXED_BF16,
                64,
                Some(ScalingType::PerChannel),
                None,
                PathPrecisionEntry::FLAG_TWO_LEVEL,
            ),
            Self::BitNet158Ternary => (
                StorageFormat::BlockQuantized(QuantScheme::BitNet158),
                PrecisionScope::MIXED_BF16,
                0,
                Some(ScalingType::PerTensor),
                None,
                0,
            ),
        };
        Ok(PathPrecisionEntry {
            weight_format: wf,
            activation_scope: act,
            kv_cache_spec: kv_cache_spec.unwrap_or(KvCachePrecisionSpec::BF16_DENSE),
            qat_ste: qat_ste.unwrap_or(QatStePolicy::NONE),
            quant_group_size: gs,
            role,
            adapter_dtype,
            has_kv_cache_spec: kv_cache_spec.is_some(),
            has_qat_ste: qat_ste.is_some(),
            fp32_coord_pinned: false,
            weight_scaling: ws,
            activation_scaling: as_,
            flags,
        })
    }
}

/// Declarative `NetRole`-scoped glob rule (0 regex!).
#[derive(Debug, Clone)]
pub struct PrecisionRule {
    pub role: NetRole,
    pub matcher: PathGlobMatcher,
    pub entry: PathPrecisionEntry,
    pub priority: u16,
}

impl PrecisionRule {
    pub fn compile(
        role: NetRole,
        glob_pattern: &str,
        entry: PathPrecisionEntry,
        priority: u16,
    ) -> ModelResult<Self> {
        Ok(Self {
            role,
            matcher: PathGlobMatcher::compile(glob_pattern)?,
            entry,
            priority,
        })
    }
}

/// Downward SQNR / quantization sensitivity feedback report (produced by L3b inspect / calibration).
#[derive(Debug, Clone)]
pub struct QuantFeedbackReport {
    pub feedback_epoch: u64,
    pub fingerprint: u64,
    pub overrides: Vec<(ParamPathId, PathPrecisionEntry)>,
}

/// 4-Domain SSOT PrecisionMapManager (0 TLS `autocast`, 0 global `sdpa_kernel`).
/// Resolves dense `ParamPathId -> PathPrecisionEntry` in O(1), enforces R6 & GATE-07 invariants.
pub struct PrecisionMapManager {
    registry: Arc<NetRegistry>,
    resolved: RwLock<Arc<Box<[PathPrecisionEntry]>>>,
    role_defaults: RwLock<BTreeMap<NetRole, PathPrecisionEntry>>,
    rules: RwLock<Vec<PrecisionRule>>,
    guard_epoch: AtomicU64,
    last_feedback_epoch: AtomicU64,
}

impl PrecisionMapManager {
    pub fn new(
        registry: Arc<NetRegistry>,
        role_defaults: BTreeMap<NetRole, PathPrecisionEntry>,
        mut rules: Vec<PrecisionRule>,
    ) -> ModelResult<Self> {
        rules.sort_by_key(|r| r.priority);
        let table = Self::materialize_table(&registry, &role_defaults, &rules)?;
        Ok(Self {
            registry,
            resolved: RwLock::new(Arc::new(table)),
            role_defaults: RwLock::new(role_defaults),
            rules: RwLock::new(rules),
            guard_epoch: AtomicU64::new(1),
            last_feedback_epoch: AtomicU64::new(0),
        })
    }

    fn materialize_table(
        registry: &NetRegistry,
        role_defaults: &BTreeMap<NetRole, PathPrecisionEntry>,
        rules: &[PrecisionRule],
    ) -> ModelResult<Box<[PathPrecisionEntry]>> {
        let params = registry.path_registry().params();
        let mut out = Vec::with_capacity(params.len());
        for desc in params {
            let mut entry = match role_defaults.get(&desc.role).copied() {
                Some(e) => e,
                None => QuantRecipePreset::Fp32Strict.into_entry(desc.role, None, None, None)?,
            };
            for rule in rules {
                if rule.role == desc.role && rule.matcher.matches(&desc.local_path) {
                    entry = rule.entry;
                    entry.role = desc.role;
                }
            }
            if desc.requires_fp32_coord {
                // GATE-07: Auto-protect coordinate-sensitive paths in FP32!
                entry.weight_format = StorageFormat::Dense(ScalarDType::F32);
                entry.activation_scope = PrecisionScope::FP32_STRICT;
                entry.fp32_coord_pinned = true;
                entry.flags |= PathPrecisionEntry::FLAG_DEFORM_PIN;
            }
            entry.validate_coord_pin(desc)?;
            out.push(entry);
        }
        Ok(out.into_boxed_slice())
    }

    pub fn resolve_4domain(
        &self,
        role: NetRole,
        path_id: ParamPathId,
    ) -> ModelResult<PathPrecisionEntry> {
        let snap = self.snapshot_table();
        let entry = snap
            .get(path_id.dense_index())
            .copied()
            .ok_or(ModelError::UnknownParamPathId(path_id))?;
        if entry.role != role {
            return Err(ModelError::InvalidArgument(
                "resolve_4domain NetRole mismatch with ParamPathId owner",
            ));
        }
        Ok(entry)
    }

    pub fn validate_grad_contract(
        &self,
        role: NetRole,
        path_id: ParamPathId,
        requires_grad: bool,
    ) -> ModelResult<()> {
        let desc = self.registry.path_registry().require(path_id)?;
        let entry = self.resolve_4domain(role, path_id)?;
        entry.validate_grad_contract(&desc.canonical_path, requires_grad)
    }

    /// Applies downward quantization feedback while rejecting stale epochs and preserving all
    /// `GATE-07` FP32 coordinate-pinned parameters!
    pub fn apply_quant_feedback(
        &self,
        role: NetRole,
        report: &QuantFeedbackReport,
    ) -> ModelResult<PrecisionUpdateReceipt> {
        let prev_fb = self.last_feedback_epoch.load(Ordering::Acquire);
        if report.feedback_epoch <= prev_fb {
            return Err(ModelError::EpochMismatch {
                expected: prev_fb + 1,
                actual: report.feedback_epoch,
            });
        }
        let mut table_guard = self.resolved.write().unwrap_or_else(|e| e.into_inner());
        let mut next: Vec<PathPrecisionEntry> = table_guard.iter().copied().collect();
        let mut updated = 0u32;
        let mut pinned_preserved = 0u16;
        for &(pid, mut proposed) in &report.overrides {
            let desc = self.registry.path_registry().require(pid)?;
            if desc.role != role {
                continue;
            }
            if desc.requires_fp32_coord || next[pid.dense_index()].fp32_coord_pinned {
                // Preserve GATE-07 FP32 pin — never downgrade coordinate paths!
                pinned_preserved = pinned_preserved.saturating_add(1);
                continue;
            }
            proposed.role = role;
            proposed.flags |= PathPrecisionEntry::FLAG_FROM_FEEDBACK;
            proposed.validate_coord_pin(desc)?;
            next[pid.dense_index()] = proposed;
            updated += 1;
        }
        *table_guard = Arc::new(next.into_boxed_slice());
        drop(table_guard);

        self.last_feedback_epoch
            .store(report.feedback_epoch, Ordering::Release);
        let prev_guard = self.guard_epoch.fetch_add(1, Ordering::AcqRel);
        Ok(PrecisionUpdateReceipt {
            prev_guard_epoch: prev_guard,
            new_guard_epoch: prev_guard + 1,
            feedback_fingerprint: report.fingerprint,
            updated_param_count: updated,
            pinned_coord_preserved: pinned_preserved,
            role_raw: role.raw(),
        })
    }

    /// Downward L4 <- L3b bridge: ingests a live [`synop_inspect::QuantRecommendationReport`]
    /// produced by `QuantSensitivityForensics` directly into `PrecisionMapManager`, preserving
    /// all `GATE-07` FP32 coordinate pins!
    pub fn apply_inspect_sqnr_report(
        &self,
        role: NetRole,
        inspect_report: &QuantRecommendationReport,
    ) -> ModelResult<PrecisionUpdateReceipt> {
        let snap = self.snapshot_table();
        let mut overrides = Vec::with_capacity(inspect_report.recommendations.len());
        for rec in &inspect_report.recommendations {
            let Some(dense_idx) = rec.path_id.checked_sub(1) else {
                continue;
            };
            if let Some(pid) = ParamPathId::from_dense_index(dense_idx as usize) {
                if let Some(base_entry) = snap.get(pid.dense_index()).copied() {
                    let mut proposed = base_entry;
                    proposed.weight_format = rec.recommended_format;
                    overrides.push((pid, proposed));
                }
            }
        }
        let fb = QuantFeedbackReport {
            feedback_epoch: inspect_report.report_epoch,
            fingerprint: inspect_report.fingerprint,
            overrides,
        };
        self.apply_quant_feedback(role, &fb)
    }

    pub fn guard_epoch(&self) -> u64 {
        self.guard_epoch.load(Ordering::Acquire)
    }

    pub fn snapshot_table(&self) -> Arc<Box<[PathPrecisionEntry]>> {
        Arc::clone(&self.resolved.read().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn rule_count(&self) -> usize {
        self.rules.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn role_default_count(&self) -> usize {
        self.role_defaults.read().unwrap_or_else(|e| e.into_inner()).len()
    }
}
