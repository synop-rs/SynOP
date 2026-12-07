//! Module `010`: `OpCode`, `OpFlags`, `OpDomainTag`, `FeatureGateMask`, `CoreOpSlot`,
//! 64B cache-line aligned `OpDescriptor`, `OpColdMeta`, `CoreOpTableView`, and `OpSchemaError`.

use core::fmt;
use core::hint::black_box;
use synop_dtype::{DTypeFormatError, ScalarDType, StorageFormat};

use crate::handles::SymDim;
use crate::meta::{AdjointPolicy, ArgSpec, LayoutContract, MetaInferenceContext, ReturnSpec};
use crate::policy::FiveAxisNumericPolicy;

/// 1/9 — ABI-frozen operator identifier (`0 = INVALID`).
///
/// Domain 256-op hex bands:
/// - Domain 1 (`ELTWISE`):       `0x0001..=0x00FF`
/// - Domain 2 (`REDUCE`):        `0x0100..=0x01FF`
/// - Domain 3 (`LINALG`):        `0x0200..=0x02FF`
/// - Domain 4 (`QUANT`):         `0x0300..=0x03FF`
/// - Domain 5 (`CONTROL_COMM`):  `0x0400..=0x04FF`
/// - Domain 6 (`VIEW`):          `0x0500..=0x05FF`
/// - Domain 7 (`SPARSE_GRAPH`):  `0x0600..=0x06FF`
/// - Domain 8 (`SPATIAL_INDEX`): `0x0700..=0x07FF`
/// - Domain 9 (`DEFORMABLE`):    `0x0800..=0x08FF`
/// - Domain 10 (`EVENT_DRIVEN`): `0x0900..=0x09FF`
/// - Domain 11 (`SPECTRAL`):     `0x0A00..=0x0AFF`
/// - Domain 12 (`TEMPORAL_SCAN`):`0x0B00..=0x0BFF`
/// - Domain 13 (`SCAN_SORT`):    `0x0C00..=0x0CFF`
/// - Domain 14 (`RAGGED_EMBED`): `0x0D00..=0x0DFF`
/// - Dynamic OOT ops:            `0x0000_8000..=0xFFFF_FFFF`
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct OpCode(pub u32);

impl OpCode {
    pub const INVALID: Self = Self(0);
    pub const CORE_MIN: u32 = 0x0000_0001;
    pub const CORE_MAX: u32 = 0x0000_7FFF;
    pub const OOT_BASE: u32 = 0x0000_8000;

    pub const fn raw(self) -> u32 {
        self.0
    }
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
    pub const fn is_core(self) -> bool {
        self.0 >= Self::CORE_MIN && self.0 <= Self::CORE_MAX
    }
    pub const fn is_oot(self) -> bool {
        self.0 >= Self::OOT_BASE
    }
    pub const fn from_core_raw(raw: u16) -> Result<Self, OpSchemaError> {
        if raw == 0 || (raw as u32) > Self::CORE_MAX {
            Err(OpSchemaError::InvalidOpCode(Self(raw as u32)))
        } else {
            Ok(Self(raw as u32))
        }
    }
    /// Computes the core 1-based domain tag (`1..=14`) from the 256-op hex band.
    pub const fn core_domain(self) -> Option<OpDomainTag> {
        if !self.is_core() {
            return None;
        }
        let band = (self.0 >> 8) + 1;
        if band >= 1 && band <= 14 {
            Some(OpDomainTag(band as u16))
        } else {
            None
        }
    }

    /// Computes the domain tag for ANY valid [`OpCode`] (core `1..=14` OR [`OpDomainTag::OOT_GENERIC`]
    /// for out-of-tree operators `>= 0x8000`).
    pub const fn domain(self) -> Option<OpDomainTag> {
        if self.is_core() {
            self.core_domain()
        } else if self.is_oot() {
            Some(OpDomainTag::OOT_GENERIC)
        } else {
            None
        }
    }
}

/// 2/9 — Immutable fixed-bit operator semantics bitmask (bits `0..=16`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Default)]
pub struct OpFlags(pub u64);

impl OpFlags {
    pub const NONE: Self = Self(0);
    pub const PURE: Self = Self(1 << 0);
    pub const POINTWISE: Self = Self(1 << 1);
    pub const REDUCTION: Self = Self(1 << 2);
    pub const VIEW_META_ONLY: Self = Self(1 << 3);
    pub const DATA_DEP_SHAPE: Self = Self(1 << 4);
    pub const DATA_DEP_VALUE: Self = Self(1 << 5);
    pub const PRNG_KEYED: Self = Self(1 << 6);
    pub const LAYOUT_CONTIGUOUS: Self = Self(1 << 7);
    pub const LAYOUT_EXACT_STRIDE: Self = Self(1 << 8);
    pub const QUANT_FUSIBLE: Self = Self(1 << 9);
    pub const PROBE_TRANSPARENT: Self = Self(1 << 10);
    // Extended domain bits (11..=16)
    pub const SPARSE_INVARIANT: Self = Self(1 << 11);
    pub const SURROGATE_ADJOINT: Self = Self(1 << 12);
    pub const ADD_ONLY_ACCUM: Self = Self(1 << 13);
    pub const IRREGULAR_GATHER: Self = Self(1 << 14);
    pub const FP32_COORD_REQUIRED: Self = Self(1 << 15);
    pub const CHANNEL_LAST_PREFERRED: Self = Self(1 << 16);

    pub const DEFINED_MASK: Self = Self((1u64 << 17) - 1);

    pub const fn raw(self) -> u64 {
        self.0
    }
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
    pub const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::DEFINED_MASK.0) != 0
    }
    pub const fn validate(self) -> Result<Self, OpSchemaError> {
        if self.has_unknown_bits() {
            Err(OpSchemaError::UnknownFlagsBits(
                self.0 & !Self::DEFINED_MASK.0,
            ))
        } else {
            Ok(self)
        }
    }
    pub const fn is_pure_pointwise_fusible(self) -> bool {
        self.contains(Self::PURE.union(Self::POINTWISE))
            && !self.intersects(Self::DATA_DEP_SHAPE.union(Self::DATA_DEP_VALUE))
    }
    pub const fn requires_fp32_coords(self) -> bool {
        self.contains(Self::FP32_COORD_REQUIRED)
    }
}

/// 3/9 — 14 core operator domain tags (1:1 with modules `014`–`027`) + OOT extension range.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct OpDomainTag(pub u16);

impl OpDomainTag {
    pub const INVALID: Self = Self(0);
    pub const ELTWISE: Self = Self(1);
    pub const REDUCE: Self = Self(2);
    pub const LINALG: Self = Self(3);
    pub const QUANT: Self = Self(4);
    pub const CONTROL_COMM: Self = Self(5);
    pub const VIEW: Self = Self(6);
    pub const SPARSE_GRAPH: Self = Self(7);
    pub const SPATIAL_INDEX: Self = Self(8);
    pub const DEFORMABLE: Self = Self(9);
    pub const EVENT_DRIVEN: Self = Self(10);
    pub const SPECTRAL: Self = Self(11);
    pub const TEMPORAL_SCAN: Self = Self(12);
    pub const SCAN_SORT: Self = Self(13);
    pub const RAGGED_EMBED: Self = Self(14);
    pub const OOT_BASE: u16 = 0x8000;
    pub const OOT_GENERIC: Self = Self(0x8000);

    pub const fn oot(vendor_domain: u16) -> Result<Self, OpSchemaError> {
        if vendor_domain == 0 || vendor_domain >= Self::OOT_BASE {
            Err(OpSchemaError::InvalidDomainTag(vendor_domain))
        } else {
            Ok(Self(Self::OOT_BASE | vendor_domain))
        }
    }

    pub const fn oot_vendor_domain(self) -> Option<u16> {
        if self.is_oot() {
            Some(self.0 & !Self::OOT_BASE)
        } else {
            None
        }
    }

    pub const fn raw(self) -> u16 {
        self.0
    }
    pub const fn is_core(self) -> bool {
        self.0 >= 1 && self.0 < Self::OOT_BASE
    }
    pub const fn is_oot(self) -> bool {
        self.0 >= Self::OOT_BASE
    }
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::ELTWISE => "eltwise",
            Self::REDUCE => "reduce",
            Self::LINALG => "linalg",
            Self::QUANT => "quant",
            Self::CONTROL_COMM => "control_comm",
            Self::VIEW => "view",
            Self::SPARSE_GRAPH => "sparse_graph",
            Self::SPATIAL_INDEX => "spatial_index",
            Self::DEFORMABLE => "deformable",
            Self::EVENT_DRIVEN => "event_driven",
            Self::SPECTRAL => "spectral",
            Self::TEMPORAL_SCAN => "temporal_scan",
            Self::SCAN_SORT => "scan_sort",
            Self::RAGGED_EMBED => "ragged_embed",
            _ if self.is_oot() => "oot",
            _ => "invalid",
        }
    }
}

/// 4/9 — Orthogonal Cargo feature pruning monoid: `(FeatureGateMask, union(|), EMPTY(0))`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Default)]
pub struct FeatureGateMask(pub u64);

impl FeatureGateMask {
    pub const EMPTY: Self = Self(0);
    // Op Axis [0..15]
    pub const OPS_CORE: Self = Self(1 << 0);
    pub const OPS_LINALG: Self = Self(1 << 1);
    pub const OPS_SDPA: Self = Self(1 << 2);
    pub const OPS_SPARSE_GRAPH: Self = Self(1 << 3);
    pub const OPS_SPATIAL_INDEX: Self = Self(1 << 4);
    pub const OPS_DEFORMABLE: Self = Self(1 << 5);
    pub const OPS_EVENT_DRIVEN: Self = Self(1 << 6);
    pub const OPS_SPECTRAL: Self = Self(1 << 7);
    pub const OPS_TEMPORAL_SCAN: Self = Self(1 << 8);
    pub const OPS_SCAN_SORT: Self = Self(1 << 9);
    pub const OPS_RAGGED_EMBED: Self = Self(1 << 10);
    pub const OPS_COMM: Self = Self(1 << 11);
    // DType Axis [16..31]
    pub const DTYPE_FP8: Self = Self(1 << 16);
    pub const DTYPE_QUANT_GGUF: Self = Self(1 << 17);
    pub const DTYPE_QUANT_MXFP4: Self = Self(1 << 18);
    pub const DTYPE_BITPACKED1: Self = Self(1 << 19);
    pub const DTYPE_COMPLEX: Self = Self(1 << 20);
    pub const DTYPE_CUSTOM_QUANT: Self = Self(1 << 21);
    // Mode Axis [32..47]
    pub const MODE_TRAIN: Self = Self(1 << 32);
    pub const MODE_INSPECT: Self = Self(1 << 33);
    pub const MODE_AOT_EXPORT: Self = Self(1 << 34);
    pub const MODE_SCHEMA_EXPORT: Self = Self(1 << 35);

    pub const fn raw(self) -> u64 {
        self.0
    }
    pub const fn union(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
    pub const fn intersect(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
    pub const fn is_satisfied_by(self, enabled: Self) -> bool {
        (self.0 & enabled.0) == self.0
    }
    pub const fn current_build() -> Self {
        #[allow(unused_mut)]
        let mut m = Self::OPS_CORE.0;
        #[cfg(feature = "ops-linalg")]
        {
            m |= Self::OPS_LINALG.0;
        }
        #[cfg(feature = "ops-sdpa")]
        {
            m |= Self::OPS_SDPA.0;
        }
        #[cfg(feature = "ops-sparse-graph")]
        {
            m |= Self::OPS_SPARSE_GRAPH.0;
        }
        #[cfg(feature = "ops-spatial-index")]
        {
            m |= Self::OPS_SPATIAL_INDEX.0;
        }
        #[cfg(feature = "ops-deformable")]
        {
            m |= Self::OPS_DEFORMABLE.0;
        }
        #[cfg(feature = "ops-event-driven")]
        {
            m |= Self::OPS_EVENT_DRIVEN.0;
        }
        #[cfg(feature = "ops-spectral")]
        {
            m |= Self::OPS_SPECTRAL.0;
        }
        #[cfg(feature = "ops-temporal-scan")]
        {
            m |= Self::OPS_TEMPORAL_SCAN.0;
        }
        #[cfg(feature = "ops-scan-sort")]
        {
            m |= Self::OPS_SCAN_SORT.0;
        }
        #[cfg(feature = "ops-ragged-embed")]
        {
            m |= Self::OPS_RAGGED_EMBED.0;
        }
        #[cfg(feature = "ops-comm")]
        {
            m |= Self::OPS_COMM.0;
        }
        #[cfg(feature = "dtype-fp8")]
        {
            m |= Self::DTYPE_FP8.0;
        }
        #[cfg(feature = "dtype-quant-gguf")]
        {
            m |= Self::DTYPE_QUANT_GGUF.0;
        }
        #[cfg(feature = "dtype-quant-mxfp4")]
        {
            m |= Self::DTYPE_QUANT_MXFP4.0;
        }
        #[cfg(feature = "dtype-bitpacked1")]
        {
            m |= Self::DTYPE_BITPACKED1.0;
        }
        #[cfg(feature = "dtype-complex")]
        {
            m |= Self::DTYPE_COMPLEX.0;
        }
        #[cfg(feature = "train")]
        {
            m |= Self::MODE_TRAIN.0;
        }
        #[cfg(feature = "inspect")]
        {
            m |= Self::MODE_INSPECT.0;
        }
        #[cfg(feature = "aot-export")]
        {
            m |= Self::MODE_AOT_EXPORT.0;
        }
        #[cfg(feature = "schema-export")]
        {
            m |= Self::MODE_SCHEMA_EXPORT.0;
        }
        Self(m)
    }
}

/// 5/9 — Dense slot index in `.rodata CORE_OP_TABLE`, decoupled from ABI-frozen `OpCode`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct CoreOpSlot(pub u16);

impl CoreOpSlot {
    pub const PRUNED: Self = Self(u16::MAX);
    pub const fn new(dense_index: u16) -> Option<Self> {
        if dense_index == u16::MAX {
            None
        } else {
            Some(Self(dense_index))
        }
    }
    pub const fn is_enabled(self) -> bool {
        self.0 != u16::MAX
    }
    pub const fn as_index(self) -> Option<usize> {
        if self.is_enabled() {
            Some(self.0 as usize)
        } else {
            None
        }
    }
}

/// 6/9 — Hot 1-cache-line (EXACT 64B, align 64) static `.rodata` operator descriptor.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct OpDescriptor {
    pub opcode: OpCode,                                                                // [0..4]
    pub domain: OpDomainTag,                                                           // [4..6]
    pub arity_in: u8,                                                                  // [6..7]
    pub arity_out: u8,                                                                 // [7..8]
    pub flags: OpFlags,                                                                // [8..16]
    pub feature_gates: FeatureGateMask,                                                // [16..24]
    pub layout: LayoutContract,                                                        // [24..32]
    pub adjoint: AdjointPolicy,                                                        // [32..40]
    pub infer_meta_fn: fn(&mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError>, // [40..48]
    pub numeric_policy: &'static FiveAxisNumericPolicy,                                // [48..56]
    pub cold: &'static OpColdMeta,                                                     // [56..64]
}

const _: () = {
    assert!(core::mem::size_of::<OpDescriptor>() == 64);
    assert!(core::mem::align_of::<OpDescriptor>() == 64);
};

impl OpDescriptor {
    pub const VARIADIC_ARITY: u8 = u8::MAX;
    pub const fn name(&self) -> &'static str {
        self.cold.name
    }
    pub const fn qualified_name(&self) -> &'static str {
        self.cold.qualified_name
    }
    pub const fn has_flag(&self, flag: OpFlags) -> bool {
        self.flags.contains(flag)
    }
    pub fn infer_meta(&self, ctx: &mut MetaInferenceContext<'_>) -> Result<(), OpSchemaError> {
        (self.infer_meta_fn)(ctx)
    }
}

/// 7/9 — Cold `.rodata` companion metadata (never touched on hot fusion/dispatch path).
#[derive(Clone, Copy, Debug)]
pub struct OpColdMeta {
    pub name: &'static str,
    pub qualified_name: &'static str,
    pub namespace: &'static str,
    pub doc: &'static str,
    pub args: &'static [ArgSpec],
    pub returns: &'static [ReturnSpec],
    pub since_abi: u32,
    pub deprecated_abi: u32,
}

/// 8/9 — Immutable zero-heap `.rodata` view pinned explicitly without `.init_array`/`#[ctor]`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoreOpTableView {
    pub ops: &'static [OpDescriptor],
    pub slots: &'static [CoreOpSlot],
    pub active_gates: FeatureGateMask,
    pub total_defined_ops: u16,
    pub pruned_ops: u16,
    pub schema_abi_version: u32,
}

impl CoreOpTableView {
    /// Pins `.rodata` static operator table & O(1) LUT against ThinLTO stripping.
    #[inline(never)]
    pub fn pin_core_op_table() -> Self {
        let ops = black_box(crate::table::CORE_OP_TABLE);
        let slots = black_box(crate::table::CORE_OP_SLOTS);
        Self {
            ops,
            slots,
            active_gates: FeatureGateMask::current_build(),
            total_defined_ops: crate::table::TOTAL_DEFINED_CORE_OPS,
            pruned_ops: crate::table::TOTAL_DEFINED_CORE_OPS.saturating_sub(ops.len() as u16),
            schema_abi_version: crate::SCHEMA_ABI_VERSION,
        }
    }

    pub const fn len(&self) -> usize {
        self.ops.len()
    }
    pub const fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// O(1) direct LUT lookup by ABI-frozen `OpCode`.
    #[inline]
    pub const fn get_by_opcode(&self, opcode: OpCode) -> Result<&'static OpDescriptor, OpSchemaError> {
        if !opcode.is_valid() {
            return Err(OpSchemaError::InvalidOpCode(opcode));
        }
        if opcode.is_oot() {
            return Err(OpSchemaError::OotOpNotInCoreTable(opcode));
        }
        let idx = opcode.raw() as usize;
        if idx >= self.slots.len() {
            return Err(OpSchemaError::UnknownCoreOpCode(opcode));
        }
        let slot = self.slots[idx];
        match slot.as_index() {
            Some(dense) => Ok(&self.ops[dense]),
            None => Err(OpSchemaError::OpPrunedByFeature { opcode }),
        }
    }

    pub const fn get_by_slot(&self, slot: CoreOpSlot) -> Option<&'static OpDescriptor> {
        match slot.as_index() {
            Some(dense) if dense < self.ops.len() => Some(&self.ops[dense]),
            _ => None,
        }
    }

    pub fn find_by_qualified_name(&self, qualified_name: &str) -> Option<&'static OpDescriptor> {
        let mut i = 0;
        while i < self.ops.len() {
            if self.ops[i].cold.qualified_name.as_bytes() == qualified_name.as_bytes() {
                return Some(&self.ops[i]);
            }
            i += 1;
        }
        None
    }
}

/// 9/9 — Pure `no_std` `Copy` error enum shared across `010`–`027`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpSchemaError {
    InvalidOpCode(OpCode),
    UnknownCoreOpCode(OpCode),
    OotOpNotInCoreTable(OpCode),
    OpPrunedByFeature { opcode: OpCode },
    ReservedCoreNamespace,
    UnknownFlagsBits(u64),
    InvalidHandleZero(&'static str),
    InvalidDeviceKind(u32),
    InvalidDomainTag(u16),
    NegativeConcreteDim(i64),
    InvalidSymDimTag(i64),
    SymDimOverflow,
    RankExceeded { rank: usize, max_rank: u8 },
    ArityMismatch { opcode: OpCode, expected: u8, actual: u8 },
    InvalidAxis { axis: i32, rank: u8 },
    ShapeRankMismatch { expected: u8, actual: u8 },
    DimMismatch { axis: u8, lhs: SymDim, rhs: SymDim },
    MissingAttribute(&'static str),
    AttrTypeMismatch(&'static str),
    UnsupportedDType { opcode: OpCode, format: StorageFormat },
    Fp32CoordViolation { opcode: OpCode, arg_index: u8, actual: ScalarDType },
    LayoutContractViolation { expected: LayoutContract, actual: LayoutContract },
    OutputBufferTooSmall { required: usize, capacity: usize },
    NumericPolicyConflict { opcode: OpCode },
    InvalidAttributeValue { name: &'static str },
    DType(DTypeFormatError),
}

impl From<DTypeFormatError> for OpSchemaError {
    fn from(e: DTypeFormatError) -> Self {
        Self::DType(e)
    }
}

impl fmt::Display for OpSchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidOpCode(c) => write!(f, "invalid OpCode(0x{:08x})", c.0),
            Self::UnknownCoreOpCode(c) => write!(f, "unknown core OpCode(0x{:04x})", c.0),
            Self::OotOpNotInCoreTable(c) => write!(f, "OOT OpCode(0x{:08x}) not in core table", c.0),
            Self::OpPrunedByFeature { opcode } => {
                write!(f, "OpCode(0x{:04x}) pruned by Cargo feature gates", opcode.0)
            }
            Self::ReservedCoreNamespace => write!(f, "cannot register OOT op in reserved core:: namespace"),
            Self::UnknownFlagsBits(bits) => write!(f, "unknown OpFlags bits: 0x{bits:016x}"),
            Self::InvalidHandleZero(ty) => write!(f, "{ty} handle cannot be zero"),
            Self::InvalidDeviceKind(k) => write!(f, "invalid DeviceKind({k})"),
            Self::InvalidDomainTag(d) => write!(f, "invalid OpDomainTag(0x{d:04x})"),
            Self::NegativeConcreteDim(v) => write!(f, "negative concrete SymDim({v})"),
            Self::InvalidSymDimTag(v) => write!(f, "invalid SymDim tag bits: 0x{:016x}", v as u64),
            Self::SymDimOverflow => write!(f, "SymDim arithmetic overflow"),
            Self::RankExceeded { rank, max_rank } => {
                write!(f, "tensor rank {rank} exceeds MAX_RANK={max_rank}")
            }
            Self::ArityMismatch { opcode, expected, actual } => write!(
                f,
                "OpCode(0x{:04x}) expected {expected} inputs, got {actual}",
                opcode.0
            ),
            Self::InvalidAxis { axis, rank } => {
                write!(f, "axis {axis} out of range for rank {rank}")
            }
            Self::ShapeRankMismatch { expected, actual } => {
                write!(f, "expected rank {expected}, got {actual}")
            }
            Self::DimMismatch { axis, lhs, rhs } => {
                write!(f, "dimension mismatch at axis {axis}: {lhs:?} vs {rhs:?}")
            }
            Self::MissingAttribute(name) => write!(f, "missing required attribute '{name}'"),
            Self::AttrTypeMismatch(name) => write!(f, "attribute type mismatch for '{name}'"),
            Self::UnsupportedDType { opcode, format } => {
                write!(f, "OpCode(0x{:04x}) does not support format {format:?}", opcode.0)
            }
            Self::Fp32CoordViolation { opcode, arg_index, actual } => write!(
                f,
                "OpCode(0x{:04x}) arg[{arg_index}] requires FP32/FP64 coordinate precision, got {actual:?}",
                opcode.0
            ),
            Self::LayoutContractViolation { expected, actual } => {
                write!(f, "layout contract violation: expected {expected:?}, got {actual:?}")
            }
            Self::OutputBufferTooSmall { required, capacity } => {
                write!(f, "output meta buffer too small: need {required}, capacity {capacity}")
            }
            Self::NumericPolicyConflict { opcode } => {
                write!(f, "numeric policy conflict for OpCode(0x{:04x})", opcode.0)
            }
            Self::InvalidAttributeValue { name } => {
                write!(f, "invalid value for attribute '{name}'")
            }
            Self::DType(e) => write!(f, "dtype error: {e:?}"),
        }
    }
}

impl core::error::Error for OpSchemaError {}
