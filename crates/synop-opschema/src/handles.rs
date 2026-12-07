//! Module `011`: ARM64 TBI/MTE-safe `SymDim` (`8B`), `SymDimId`, `ShardingSpecId`, `PathId`,
//! `AliasGroupId`, `RegionId`, `DeviceKind`, `DeviceId`, and `DeviceHandle` (`8B repr(C)`).

use core::num::NonZeroU32;

use crate::descriptor::OpSchemaError;

/// 1/9 — ARM64 TBI/MTE/HWASan-safe 8B symbolic-or-concrete dimension.
///
/// Exact 64-bit encoding:
/// - `bit[63] == 0` (`raw >= 0`):           Concrete non-negative dimension `0..=i64::MAX` (0 shifts on fast path)
/// - `bits[63:32] == 0x8000_0000` (`0b10`): Symbolic arena handle `SymDimId(bits[31:0])`
/// - `bits[63:62] == 0b11` (incl. `-1`):    Permanently INVALID
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SymDim(i64);

const _: () = {
    assert!(core::mem::size_of::<SymDim>() == 8);
    assert!(core::mem::align_of::<SymDim>() == 8);
};

impl SymDim {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const SYM_TAG_MASK: u64 = 0xFFFF_FFFF_0000_0000;
    pub const SYM_TAG_PREFIX: u64 = 0x8000_0000_0000_0000;

    pub const fn concrete(val: i64) -> Result<Self, OpSchemaError> {
        if val < 0 {
            Err(OpSchemaError::NegativeConcreteDim(val))
        } else {
            Ok(Self(val))
        }
    }
    pub const fn concrete_const(val: i64) -> Self {
        assert!(val >= 0, "SymDim concrete dimension must be non-negative");
        Self(val)
    }
    pub const fn from_sym_id(id: SymDimId) -> Self {
        Self((Self::SYM_TAG_PREFIX | (id.0 as u64)) as i64)
    }
    pub const fn try_from_raw(raw: i64) -> Result<Self, OpSchemaError> {
        if raw >= 0 || ((raw as u64) & Self::SYM_TAG_MASK) == Self::SYM_TAG_PREFIX {
            Ok(Self(raw))
        } else {
            Err(OpSchemaError::InvalidSymDimTag(raw))
        }
    }
    pub const fn raw_bits(self) -> i64 {
        self.0
    }
    pub const fn is_concrete(self) -> bool {
        self.0 >= 0
    }
    pub const fn is_symbolic(self) -> bool {
        ((self.0 as u64) & Self::SYM_TAG_MASK) == Self::SYM_TAG_PREFIX
    }
    pub const fn as_concrete(self) -> Option<i64> {
        if self.0 >= 0 {
            Some(self.0)
        } else {
            None
        }
    }
    pub const fn as_sym_id(self) -> Option<SymDimId> {
        if self.is_symbolic() {
            Some(SymDimId((self.0 as u64) as u32))
        } else {
            None
        }
    }
}

/// 2/9 — Dense 0-based arena handle into the symbolic expression engine.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct SymDimId(pub u32);
const _: () = assert!(core::mem::size_of::<SymDimId>() == 4);

impl SymDimId {
    pub const fn raw(self) -> u32 {
        self.0
    }
    pub const fn to_sym_dim(self) -> SymDim {
        SymDim::from_sym_id(self)
    }
}

/// 3/9 — Interned 4B sharding spec handle (`Option<ShardingSpecId> == 4B` via `NonZeroU32`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct ShardingSpecId(NonZeroU32);
const _: () = {
    assert!(core::mem::size_of::<ShardingSpecId>() == 4);
    assert!(core::mem::size_of::<Option<ShardingSpecId>>() == 4);
};

impl ShardingSpecId {
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }
    pub const fn try_new(raw: u32) -> Result<Self, OpSchemaError> {
        match Self::new(raw) {
            Some(id) => Ok(id),
            None => Err(OpSchemaError::InvalidHandleZero("ShardingSpecId")),
        }
    }
    pub const fn from_nonzero(v: NonZeroU32) -> Self {
        Self(v)
    }
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// 4/9 — Canonical interned module-tree parameter/activation path handle (`Option == 4B`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct PathId(NonZeroU32);
const _: () = {
    assert!(core::mem::size_of::<PathId>() == 4);
    assert!(core::mem::size_of::<Option<PathId>>() == 4);
};

impl PathId {
    pub const ROOT: Self = Self(NonZeroU32::MIN);
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }
    pub const fn try_new(raw: u32) -> Result<Self, OpSchemaError> {
        match Self::new(raw) {
            Some(id) => Ok(id),
            None => Err(OpSchemaError::InvalidHandleZero("PathId")),
        }
    }
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// 5/9 — Canonical weight-tying / storage-alias group handle (`Option == 4B`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct AliasGroupId(NonZeroU32);
const _: () = {
    assert!(core::mem::size_of::<AliasGroupId>() == 4);
    assert!(core::mem::size_of::<Option<AliasGroupId>>() == 4);
};

impl AliasGroupId {
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }
    pub const fn try_new(raw: u32) -> Result<Self, OpSchemaError> {
        match Self::new(raw) {
            Some(id) => Ok(id),
            None => Err(OpSchemaError::InvalidHandleZero("AliasGroupId")),
        }
    }
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// 6/9 — Structured IR region handle (`0 = root region`, shared by `SdpaAttrs` score_mod & `Cond`/`While`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Default)]
pub struct RegionId(pub u32);
const _: () = assert!(core::mem::size_of::<RegionId>() == 4);

impl RegionId {
    pub const ROOT: Self = Self(0);
    pub const fn raw(self) -> u32 {
        self.0
    }
    pub const fn is_root(self) -> bool {
        self.0 == 0
    }
}

/// 7/9 — Transparent `u32` device kind (`1:1` C99 `SynopDeviceKind`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct DeviceKind(pub u32);
const _: () = assert!(core::mem::size_of::<DeviceKind>() == 4);

impl DeviceKind {
    pub const INVALID: Self = Self(0);
    pub const CPU: Self = Self(1);
    pub const CUDA: Self = Self(2);
    pub const ROCM: Self = Self(3);
    pub const METAL: Self = Self(4);
    pub const VULKAN: Self = Self(5);
    pub const TPU: Self = Self(6);
    pub const NPU: Self = Self(7);
    pub const WEBGPU: Self = Self(8);
    pub const OOT_BASE: u32 = 0x8000_0000;

    pub const fn raw(self) -> u32 {
        self.0
    }
    pub const fn is_valid(self) -> bool {
        self.0 != 0
    }
    pub const fn is_builtin(self) -> bool {
        self.0 >= 1 && self.0 <= Self::WEBGPU.0
    }
    pub const fn is_oot(self) -> bool {
        self.0 >= Self::OOT_BASE
    }
    pub const fn oot(vendor_id: u32) -> Result<Self, OpSchemaError> {
        if vendor_id == 0 || vendor_id >= Self::OOT_BASE {
            Err(OpSchemaError::InvalidDeviceKind(vendor_id))
        } else {
            Ok(Self(Self::OOT_BASE | vendor_id))
        }
    }
    pub const fn oot_vendor_id(self) -> Option<u32> {
        if self.is_oot() {
            Some(self.0 & !Self::OOT_BASE)
        } else {
            None
        }
    }
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::CPU => "cpu",
            Self::CUDA => "cuda",
            Self::ROCM => "rocm",
            Self::METAL => "metal",
            Self::VULKAN => "vulkan",
            Self::TPU => "tpu",
            Self::NPU => "npu",
            Self::WEBGPU => "webgpu",
            _ if self.is_oot() => "oot",
            _ => "invalid",
        }
    }
}

/// 8/9 — Per-kind physical/logical device ordinal (`0, 1, ...`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Default)]
pub struct DeviceId(pub u32);
const _: () = assert!(core::mem::size_of::<DeviceId>() == 4);

impl DeviceId {
    pub const ZERO: Self = Self(0);
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// 9/9 — Canonical 8B C-ABI device identifier.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct DeviceHandle {
    pub kind: DeviceKind,
    pub id: DeviceId,
}
const _: () = {
    assert!(core::mem::size_of::<DeviceHandle>() == 8);
    assert!(core::mem::align_of::<DeviceHandle>() == 4);
};

impl DeviceHandle {
    pub const INVALID: Self = Self {
        kind: DeviceKind::INVALID,
        id: DeviceId::ZERO,
    };
    pub const fn new(kind: DeviceKind, id: DeviceId) -> Self {
        Self { kind, id }
    }
    pub const fn cpu(id: u32) -> Self {
        Self {
            kind: DeviceKind::CPU,
            id: DeviceId(id),
        }
    }
    pub const fn cuda(id: u32) -> Self {
        Self {
            kind: DeviceKind::CUDA,
            id: DeviceId(id),
        }
    }
    pub const fn is_valid(self) -> bool {
        self.kind.is_valid()
    }
    pub const fn is_host_cpu(self) -> bool {
        self.kind.0 == DeviceKind::CPU.0
    }
    pub const fn to_u64_key(self) -> u64 {
        ((self.kind.0 as u64) << 32) | (self.id.0 as u64)
    }
}
