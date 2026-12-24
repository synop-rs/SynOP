//! `001`: 8B `StorageFormat`, 25-variant `ScalarDType`, 4B `CompactFloatSpec`,
//! fixed C99 ABI tags, and pure `const fn` `AccumulationPolicyTable`.

use core::fmt;

use crate::quant::{QuantBlockSpec, QuantScheme};
use crate::softfloat::{FloatSpec, NanEncoding, OverflowPolicy, SoftFloatError, ZeroPolicy};

/// 2-byte open OOT custom quantization scheme identifier (`0x8000..=0xFFFF`).
/// Mirrors `DeviceKind::OOT_BASE` and `OpCode::OOT_BASE` so external quantization formats
/// (QuIP#, AQLM, NVFP6, custom 3-bit codecs) can plug into [`StorageFormat::CustomQuant`]
/// without modifying `synop-dtype` core!
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CustomQuantId(pub u16);

impl CustomQuantId {
    pub const OOT_BASE: u16 = 0x8000;

    pub const fn oot(vendor_scheme_id: u16) -> Result<Self, DTypeFormatError> {
        if vendor_scheme_id == 0 || vendor_scheme_id >= Self::OOT_BASE {
            Err(DTypeFormatError::InvalidCustomQuantId(vendor_scheme_id))
        } else {
            Ok(Self(Self::OOT_BASE | vendor_scheme_id))
        }
    }

    pub const fn from_raw(raw: u16) -> Result<Self, DTypeFormatError> {
        if raw < Self::OOT_BASE {
            Err(DTypeFormatError::InvalidCustomQuantId(raw))
        } else {
            Ok(Self(raw))
        }
    }

    pub const fn raw(self) -> u16 {
        self.0
    }

    pub const fn vendor_scheme_id(self) -> u16 {
        self.0 & !Self::OOT_BASE
    }

    pub const fn is_oot(self) -> bool {
        self.0 >= Self::OOT_BASE
    }
}

/// 8-byte canonical tensor storage format (Gate 0 §2.1 #1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageFormat {
    Dense(ScalarDType),
    BlockQuantized(QuantScheme),
    PackedSubByte(CompactFloatSpec),
    BitPacked1,
    CustomFloat(CompactFloatSpec),
    CustomQuant(CustomQuantId),
}

const _: () = {
    assert!(core::mem::size_of::<CustomQuantId>() == 2);
    assert!(core::mem::size_of::<StorageFormat>() == 8);
    assert!(core::mem::align_of::<StorageFormat>() == 4);
    assert!(core::mem::size_of::<ScalarDType>() == 1);
    assert!(core::mem::size_of::<Option<ScalarDType>>() == 1);
    assert!(core::mem::size_of::<CompactFloatSpec>() == 4);
    assert!(core::mem::size_of::<SynopDTypeTag>() == 4);
    assert!(core::mem::size_of::<SynopStorageFormatTag>() == 4);
};

impl StorageFormat {
    /// Returns the fixed C99 ABI storage format tag.
    pub const fn abi_tag(self) -> SynopStorageFormatTag {
        match self {
            Self::Dense(_) => SynopStorageFormatTag(SynopStorageFormatTag::DENSE),
            Self::BlockQuantized(_) => {
                SynopStorageFormatTag(SynopStorageFormatTag::BLOCK_QUANTIZED)
            }
            Self::PackedSubByte(_) => SynopStorageFormatTag(SynopStorageFormatTag::PACKED_SUBBYTE),
            Self::BitPacked1 => SynopStorageFormatTag(SynopStorageFormatTag::BIT_PACKED1),
            Self::CustomFloat(_) => SynopStorageFormatTag(SynopStorageFormatTag::CUSTOM_FLOAT),
            Self::CustomQuant(_) => SynopStorageFormatTag(SynopStorageFormatTag::CUSTOM_QUANT),
        }
    }

    pub const fn as_dense(self) -> Option<ScalarDType> {
        match self {
            Self::Dense(dt) => Some(dt),
            _ => None,
        }
    }

    pub const fn as_quant_scheme(self) -> Option<QuantScheme> {
        match self {
            Self::BlockQuantized(scheme) => Some(scheme),
            _ => None,
        }
    }

    pub const fn as_custom_quant(self) -> Option<CustomQuantId> {
        match self {
            Self::CustomQuant(id) => Some(id),
            _ => None,
        }
    }

    /// PyTorch 2.6+ `torch.float4_e2m1fn_x2` packed 4-bit float storage (`2 elems / byte`, unscaled).
    pub const fn fp4_e2m1_x2() -> Self {
        match CompactFloatSpec::from_spec(FloatSpec::FP4_E2M1FN) {
            Ok(c) => Self::PackedSubByte(c),
            Err(_) => panic!("valid FP4_E2M1FN spec"),
        }
    }

    /// OCP Microscaling MXFP4 (`32 elems / 16B + E8M0 scale`).
    pub const fn mxfp4() -> Self {
        Self::BlockQuantized(QuantScheme::Mxfp4E2M1)
    }

    /// NVIDIA Blackwell NVFP4 (`16 elems / 8B + E4M3FN block scale + F32 tensor scale`).
    pub const fn nvfp4() -> Self {
        Self::BlockQuantized(QuantScheme::Nvfp4E2M1)
    }

    /// QLoRA NormalFloat4 (`64 elems / 32B + double-quantized scale`).
    pub const fn nf4() -> Self {
        Self::BlockQuantized(QuantScheme::Nf4)
    }

    pub const fn quant_block_spec(self) -> Option<QuantBlockSpec> {
        match self {
            Self::BlockQuantized(scheme) => Some(scheme.block_spec()),
            Self::PackedSubByte(spec) => Some(QuantBlockSpec::for_packed_subbyte(spec)),
            _ => None,
        }
    }

    pub const fn is_byte_addressable(self) -> bool {
        match self {
            Self::Dense(_) => true,
            Self::CustomFloat(spec) => !spec.is_sub_byte(),
            Self::BlockQuantized(_)
            | Self::PackedSubByte(_)
            | Self::BitPacked1
            | Self::CustomQuant(_) => false,
        }
    }

    pub const fn is_sub_byte_or_packed(self) -> bool {
        !self.is_byte_addressable()
    }

    pub const fn logical_elem_bits(self) -> Option<u8> {
        match self {
            Self::Dense(dt) => Some((dt.byte_size() * 8) as u8),
            Self::PackedSubByte(spec) | Self::CustomFloat(spec) => Some(spec.total_bits()),
            Self::BitPacked1 => Some(1),
            Self::BlockQuantized(_) | Self::CustomQuant(_) => None,
        }
    }

    /// Computes exact physical data byte size for `numel` elements without overflow.
    pub const fn checked_byte_size(self, numel: u64) -> Result<u64, DTypeFormatError> {
        match self {
            Self::Dense(dt) => match numel.checked_mul(dt.byte_size() as u64) {
                Some(bytes) => Ok(bytes),
                None => Err(DTypeFormatError::ByteSizeOverflow { numel }),
            },
            Self::BitPacked1 => {
                // 64-bit word-aligned BitPacked1 storage (8 bytes per 64 bits).
                match numel.checked_add(63) {
                    Some(n) => {
                        let words = n / 64;
                        match words.checked_mul(8) {
                            Some(bytes) => Ok(bytes),
                            None => Err(DTypeFormatError::ByteSizeOverflow { numel }),
                        }
                    }
                    None => Err(DTypeFormatError::ByteSizeOverflow { numel }),
                }
            }
            Self::BlockQuantized(scheme) => {
                let spec = scheme.block_spec();
                let blk = spec.block_elements as u64;
                if numel % blk != 0 {
                    return Err(DTypeFormatError::UnalignedSubByteCount {
                        numel,
                        align_elems: blk,
                    });
                }
                let blocks = numel / blk;
                match blocks.checked_mul(spec.data_block_bytes as u64) {
                    Some(bytes) => Ok(bytes),
                    None => Err(DTypeFormatError::ByteSizeOverflow { numel }),
                }
            }
            Self::PackedSubByte(spec) => {
                let w = spec.total_bits() as u64;
                let g = gcd_u64(w, 8);
                let group_elems = 8 / g;
                let group_bytes = w / g;
                if numel % group_elems != 0 {
                    return Err(DTypeFormatError::UnalignedSubByteCount {
                        numel,
                        align_elems: group_elems,
                    });
                }
                let groups = numel / group_elems;
                match groups.checked_mul(group_bytes) {
                    Some(bytes) => Ok(bytes),
                    None => Err(DTypeFormatError::ByteSizeOverflow { numel }),
                }
            }
            Self::CustomFloat(spec) => {
                if spec.is_sub_byte() {
                    return Err(DTypeFormatError::SubByteNotByteAddressable(spec));
                }
                let bytes_per_elem = (spec.total_bits() as u64).div_ceil(8);
                match numel.checked_mul(bytes_per_elem) {
                    Some(bytes) => Ok(bytes),
                    None => Err(DTypeFormatError::ByteSizeOverflow { numel }),
                }
            }
            Self::CustomQuant(id) => Err(DTypeFormatError::UnregisteredCustomQuant(id.raw())),
        }
    }

    /// Runtime-aware byte size calculation supporting dynamically registered [`Self::CustomQuant`]
    /// codecs via [`crate::quant::CustomQuantRegistry`] (with `std`), falling back to [`Self::checked_byte_size`].
    #[cfg(any(test, feature = "std"))]
    pub fn checked_byte_size_runtime(self, numel: u64) -> Result<u64, DTypeFormatError> {
        match self {
            Self::CustomQuant(id) => crate::quant::CustomQuantRegistry::checked_byte_size(id, numel),
            other => other.checked_byte_size(numel),
        }
    }
}

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// 33 byte-addressable scalar data types (`>= 8` bits, `1B` NonZero-niche enum).
/// Covers ALL PyTorch 2.6+ scalar/complex/affine-quant types plus IEEE-754 Quad `F128`/`C256` and 9x FP8.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarDType {
    Bool = 1,
    U8 = 2,
    I8 = 3,
    U16 = 4,
    I16 = 5,
    U32 = 6,
    I32 = 7,
    U64 = 8,
    I64 = 9,
    U128 = 10,
    I128 = 11,
    QInt8 = 12,
    QUInt8 = 13,
    QInt32 = 14,
    F16 = 16,
    BF16 = 17,
    TF32 = 18,
    F32 = 19,
    F64 = 20,
    F128 = 21,
    F8E4M3FN = 32,
    F8E5M2 = 33,
    F8E4M3FNUZ = 34,
    F8E5M2FNUZ = 35,
    F8E8M0FNU = 36,
    F8E5M3FNU = 37,
    F8E3M4 = 38,
    F8E4M3 = 39,
    F8E4M3B11FNUZ = 40,
    BC32 = 46,
    C32 = 47,
    C64 = 48,
    C128 = 49,
    C256 = 50,
}

impl ScalarDType {
    /// Complete ordered list of all 33 concrete `ScalarDType` variants.
    pub const ALL: &'static [ScalarDType] = &[
        Self::Bool,
        Self::U8,
        Self::I8,
        Self::U16,
        Self::I16,
        Self::U32,
        Self::I32,
        Self::U64,
        Self::I64,
        Self::U128,
        Self::I128,
        Self::QInt8,
        Self::QUInt8,
        Self::QInt32,
        Self::F16,
        Self::BF16,
        Self::TF32,
        Self::F32,
        Self::F64,
        Self::F128,
        Self::F8E4M3FN,
        Self::F8E5M2,
        Self::F8E4M3FNUZ,
        Self::F8E5M2FNUZ,
        Self::F8E8M0FNU,
        Self::F8E5M3FNU,
        Self::F8E3M4,
        Self::F8E4M3,
        Self::F8E4M3B11FNUZ,
        Self::BC32,
        Self::C32,
        Self::C64,
        Self::C128,
        Self::C256,
    ];

    pub const fn abi_tag(self) -> SynopDTypeTag {
        SynopDTypeTag(self as u8 as u32)
    }

    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bool
            | Self::U8
            | Self::I8
            | Self::QInt8
            | Self::QUInt8
            | Self::F8E4M3FN
            | Self::F8E5M2
            | Self::F8E4M3FNUZ
            | Self::F8E5M2FNUZ
            | Self::F8E8M0FNU
            | Self::F8E5M3FNU
            | Self::F8E3M4
            | Self::F8E4M3
            | Self::F8E4M3B11FNUZ => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::QInt32 | Self::TF32 | Self::F32 | Self::BC32 | Self::C32 => 4,
            Self::U64 | Self::I64 | Self::F64 | Self::C64 => 8,
            Self::U128 | Self::I128 | Self::F128 | Self::C128 => 16,
            Self::C256 => 32,
        }
    }

    pub const fn align_bytes(self) -> usize {
        match self {
            Self::BC32 | Self::C32 => 2,
            Self::C64 => 4,
            Self::C128 => 8,
            Self::C256 => 16,
            other => other.byte_size(),
        }
    }

    pub const fn category(self) -> DTypeCategory {
        match self {
            Self::Bool => DTypeCategory::Bool,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::U128 => DTypeCategory::UnsignedInt,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::I128 => DTypeCategory::SignedInt,
            Self::QInt8 | Self::QUInt8 | Self::QInt32 => DTypeCategory::QuantizedAffine,
            Self::F16 | Self::BF16 | Self::TF32 | Self::F32 | Self::F64 | Self::F128 => {
                DTypeCategory::StandardFloat
            }
            Self::F8E4M3FN
            | Self::F8E5M2
            | Self::F8E4M3FNUZ
            | Self::F8E5M2FNUZ
            | Self::F8E8M0FNU
            | Self::F8E5M3FNU
            | Self::F8E3M4
            | Self::F8E4M3
            | Self::F8E4M3B11FNUZ => DTypeCategory::Float8,
            Self::BC32 | Self::C32 | Self::C64 | Self::C128 | Self::C256 => DTypeCategory::Complex,
        }
    }

    pub const fn is_signed(self) -> bool {
        !matches!(
            self,
            Self::Bool
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
                | Self::U128
                | Self::QUInt8
                | Self::F8E8M0FNU
                | Self::F8E5M3FNU
        )
    }

    pub const fn is_floating(self) -> bool {
        matches!(
            self.category(),
            DTypeCategory::StandardFloat | DTypeCategory::Float8
        )
    }

    pub const fn is_float8(self) -> bool {
        matches!(self.category(), DTypeCategory::Float8)
    }

    pub const fn is_integer(self) -> bool {
        matches!(
            self.category(),
            DTypeCategory::UnsignedInt | DTypeCategory::SignedInt
        )
    }

    pub const fn is_quantized_affine(self) -> bool {
        matches!(self.category(), DTypeCategory::QuantizedAffine)
    }

    pub const fn is_complex(self) -> bool {
        matches!(self.category(), DTypeCategory::Complex)
    }

    pub const fn is_scale_only(self) -> bool {
        matches!(self, Self::F8E8M0FNU)
    }

    pub const fn real_component_dtype(self) -> ScalarDType {
        match self {
            Self::BC32 => Self::BF16,
            Self::C32 => Self::F16,
            Self::C64 => Self::F32,
            Self::C128 => Self::F64,
            Self::C256 => Self::F128,
            other => other,
        }
    }

    pub const fn float_spec(self) -> Option<FloatSpec> {
        match self {
            Self::F16 => Some(FloatSpec::F16),
            Self::BF16 => Some(FloatSpec::BF16),
            Self::TF32 => Some(FloatSpec::TF32),
            Self::F32 => Some(FloatSpec::F32),
            Self::F64 => Some(FloatSpec::F64),
            Self::F8E4M3FN => Some(FloatSpec::F8_E4M3FN),
            Self::F8E5M2 => Some(FloatSpec::F8_E5M2),
            Self::F8E4M3FNUZ => Some(FloatSpec::F8_E4M3FNUZ),
            Self::F8E5M2FNUZ => Some(FloatSpec::F8_E5M2FNUZ),
            Self::F8E8M0FNU => Some(FloatSpec::F8_E8M0FNU),
            Self::F8E5M3FNU => Some(FloatSpec::F8_E5M3FNU),
            Self::F8E3M4 => Some(FloatSpec::F8_E3M4),
            Self::F8E4M3 => Some(FloatSpec::F8_E4M3),
            Self::F8E4M3B11FNUZ => Some(FloatSpec::F8_E4M3B11FNUZ),
            _ => None,
        }
    }

    pub const fn canonical_name(self) -> &'static str {
        AccumulationPolicyTable::canonical_name(self)
    }
}

/// 32-bit lossless bit-packed floating-point specification (`4+6+12+4+6 = 32` bits).
///
/// Wraps [`core::num::NonZeroU32`] (`exp_bits >= 1` guarantees non-zero bits), giving
/// `Option<CompactFloatSpec>` a 4-byte niche-optimized layout.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CompactFloatSpec(core::num::NonZeroU32);

impl CompactFloatSpec {
    /// Packs a validated [`FloatSpec`] losslessly into 32 bits.
    pub const fn from_spec(spec: FloatSpec) -> Result<Self, SoftFloatError> {
        if let Err(e) = spec.validate() {
            return Err(e);
        }
        if spec.exp_bits == 0 || spec.exp_bits > 15 {
            return Err(SoftFloatError::InvalidExpBits(spec.exp_bits));
        }
        if spec.mantissa_bits > 63 {
            return Err(SoftFloatError::InvalidMantissaBits(spec.mantissa_bits));
        }
        if spec.bias < -2048 || spec.bias > 2047 {
            return Err(SoftFloatError::BiasOutOfRange(spec.bias));
        }
        let bias_bits = (spec.bias & 0x0FFF) as u32;
        let flags = ((spec.has_inf as u32) << 22)
            | ((spec.has_nan as u32) << 23)
            | ((spec.supports_subnormal as u32) << 24)
            | ((spec.is_signed as u32) << 25);
        let policies = ((spec.overflow as u32) << 26)
            | ((spec.zero as u32) << 28)
            | ((spec.nan_enc as u32) << 30);
        let raw = (spec.exp_bits as u32)
            | ((spec.mantissa_bits as u32) << 4)
            | (bias_bits << 10)
            | flags
            | policies;
        match core::num::NonZeroU32::new(raw) {
            Some(nz) => Ok(Self(nz)),
            None => Err(SoftFloatError::InvalidCompactEncoding(raw)),
        }
    }

    /// Validates and constructs a [`CompactFloatSpec`] from raw packed bits.
    pub const fn try_from_raw(raw: u32) -> Result<Self, SoftFloatError> {
        let nz = match core::num::NonZeroU32::new(raw) {
            Some(nz) => nz,
            None => return Err(SoftFloatError::InvalidCompactEncoding(raw)),
        };
        let ovf_raw = ((raw >> 26) & 0x3) as u8;
        let zero_raw = ((raw >> 28) & 0x3) as u8;
        if ovf_raw > 2 || zero_raw > 2 {
            return Err(SoftFloatError::InvalidCompactEncoding(raw));
        }
        let candidate = Self(nz);
        let spec = candidate.unpack();
        if let Err(e) = spec.validate() {
            return Err(e);
        }
        Ok(candidate)
    }

    pub const fn raw(self) -> u32 {
        self.0.get()
    }

    pub const fn unpack(self) -> FloatSpec {
        let raw = self.0.get();
        let exp_bits = (raw & 0x0F) as u8;
        let mantissa_bits = ((raw >> 4) & 0x3F) as u8;
        // Sign-extend 12-bit two's complement bias in [-2048, +2047].
        let bias_u = ((raw >> 10) & 0x0FFF) as i32;
        let bias = (bias_u << 20) >> 20;
        let has_inf = ((raw >> 22) & 1) != 0;
        let has_nan = ((raw >> 23) & 1) != 0;
        let supports_subnormal = ((raw >> 24) & 1) != 0;
        let is_signed = ((raw >> 25) & 1) != 0;
        let overflow = match (raw >> 26) & 0x3 {
            0 => OverflowPolicy::Saturate,
            1 => OverflowPolicy::ToInf,
            _ => OverflowPolicy::ToNan,
        };
        let zero = match (raw >> 28) & 0x3 {
            0 => ZeroPolicy::SignedZero,
            1 => ZeroPolicy::UnsignedZeroOnly,
            _ => ZeroPolicy::NoZero,
        };
        let nan_enc = match (raw >> 30) & 0x3 {
            0 => NanEncoding::IeeePayload,
            1 => NanEncoding::AllOnesMantissa,
            2 => NanEncoding::NegativeZeroSlot,
            _ => NanEncoding::MaxExponentAllOnes,
        };
        FloatSpec {
            exp_bits,
            mantissa_bits,
            bias,
            has_inf,
            has_nan,
            supports_subnormal,
            is_signed,
            overflow,
            zero,
            nan_enc,
        }
    }

    pub const fn total_bits(self) -> u8 {
        let raw = self.0.get();
        let exp_bits = (raw & 0x0F) as u8;
        let mantissa_bits = ((raw >> 4) & 0x3F) as u8;
        let sign_bit = ((raw >> 25) & 1) as u8;
        sign_bit + exp_bits + mantissa_bits
    }

    pub const fn is_sub_byte(self) -> bool {
        self.total_bits() < 8
    }
}

/// Fixed C99 ABI `typedef uint32_t SynopDTypeTag;` (`0 = INVALID`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SynopDTypeTag(pub u32);

impl SynopDTypeTag {
    pub const INVALID: u32 = 0;
    pub const BOOL: u32 = 1;
    pub const U8: u32 = 2;
    pub const I8: u32 = 3;
    pub const U16: u32 = 4;
    pub const I16: u32 = 5;
    pub const U32: u32 = 6;
    pub const I32: u32 = 7;
    pub const U64: u32 = 8;
    pub const I64: u32 = 9;
    pub const U128: u32 = 10;
    pub const I128: u32 = 11;
    pub const QINT8: u32 = 12;
    pub const QUINT8: u32 = 13;
    pub const QINT32: u32 = 14;
    pub const F16: u32 = 16;
    pub const BF16: u32 = 17;
    pub const TF32: u32 = 18;
    pub const F32: u32 = 19;
    pub const F64: u32 = 20;
    pub const F128: u32 = 21;
    pub const F8E4M3FN: u32 = 32;
    pub const F8E5M2: u32 = 33;
    pub const F8E4M3FNUZ: u32 = 34;
    pub const F8E5M2FNUZ: u32 = 35;
    pub const F8E8M0FNU: u32 = 36;
    pub const F8E5M3FNU: u32 = 37;
    pub const F8E3M4: u32 = 38;
    pub const F8E4M3: u32 = 39;
    pub const F8E4M3B11FNUZ: u32 = 40;
    pub const BC32: u32 = 46;
    pub const C32: u32 = 47;
    pub const C64: u32 = 48;
    pub const C128: u32 = 49;
    pub const C256: u32 = 50;

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn is_valid(self) -> bool {
        self.into_scalar_dtype().is_ok()
    }

    pub const fn into_scalar_dtype(self) -> Result<ScalarDType, DTypeFormatError> {
        match self.0 {
            Self::BOOL => Ok(ScalarDType::Bool),
            Self::U8 => Ok(ScalarDType::U8),
            Self::I8 => Ok(ScalarDType::I8),
            Self::U16 => Ok(ScalarDType::U16),
            Self::I16 => Ok(ScalarDType::I16),
            Self::U32 => Ok(ScalarDType::U32),
            Self::I32 => Ok(ScalarDType::I32),
            Self::U64 => Ok(ScalarDType::U64),
            Self::I64 => Ok(ScalarDType::I64),
            Self::U128 => Ok(ScalarDType::U128),
            Self::I128 => Ok(ScalarDType::I128),
            Self::QINT8 => Ok(ScalarDType::QInt8),
            Self::QUINT8 => Ok(ScalarDType::QUInt8),
            Self::QINT32 => Ok(ScalarDType::QInt32),
            Self::F16 => Ok(ScalarDType::F16),
            Self::BF16 => Ok(ScalarDType::BF16),
            Self::TF32 => Ok(ScalarDType::TF32),
            Self::F32 => Ok(ScalarDType::F32),
            Self::F64 => Ok(ScalarDType::F64),
            Self::F128 => Ok(ScalarDType::F128),
            Self::F8E4M3FN => Ok(ScalarDType::F8E4M3FN),
            Self::F8E5M2 => Ok(ScalarDType::F8E5M2),
            Self::F8E4M3FNUZ => Ok(ScalarDType::F8E4M3FNUZ),
            Self::F8E5M2FNUZ => Ok(ScalarDType::F8E5M2FNUZ),
            Self::F8E8M0FNU => Ok(ScalarDType::F8E8M0FNU),
            Self::F8E5M3FNU => Ok(ScalarDType::F8E5M3FNU),
            Self::F8E3M4 => Ok(ScalarDType::F8E3M4),
            Self::F8E4M3 => Ok(ScalarDType::F8E4M3),
            Self::F8E4M3B11FNUZ => Ok(ScalarDType::F8E4M3B11FNUZ),
            Self::BC32 => Ok(ScalarDType::BC32),
            Self::C32 => Ok(ScalarDType::C32),
            Self::C64 => Ok(ScalarDType::C64),
            Self::C128 => Ok(ScalarDType::C128),
            Self::C256 => Ok(ScalarDType::C256),
            other => Err(DTypeFormatError::UnknownDTypeTag(other)),
        }
    }
}

/// Fixed C99 ABI `typedef uint32_t SynopStorageFormatTag;` (`0 = INVALID`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SynopStorageFormatTag(pub u32);

impl SynopStorageFormatTag {
    pub const INVALID: u32 = 0;
    pub const DENSE: u32 = 1;
    pub const BLOCK_QUANTIZED: u32 = 2;
    pub const BIT_PACKED1: u32 = 3;
    pub const CUSTOM_FLOAT: u32 = 4;
    pub const PACKED_SUBBYTE: u32 = 5;
    pub const CUSTOM_QUANT: u32 = 6;

    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Coarse numeric family classification for [`ScalarDType`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DTypeCategory {
    Bool = 0,
    UnsignedInt = 1,
    SignedInt = 2,
    StandardFloat = 3,
    Float8 = 4,
    Complex = 5,
    QuantizedAffine = 6,
}

/// Static cast classification between two dense [`ScalarDType`]s.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CastKind {
    Identity = 0,
    Lossless = 1,
    Narrowing = 2,
    SignChange = 3,
    FloatIntBridge = 4,
    ComplexToReal = 5,
    RequiresExplicitScale = 6,
}

/// Pure `const fn` zero-mutex accumulation, promotion, cast, and name policy table.
#[derive(Debug, Clone, Copy, Default)]
pub struct AccumulationPolicyTable;

impl AccumulationPolicyTable {
    pub const fn default_gemm_accum(input: ScalarDType) -> ScalarDType {
        match input {
            ScalarDType::F128 => ScalarDType::F128,
            ScalarDType::F64 => ScalarDType::F64,
            ScalarDType::BC32 | ScalarDType::C32 | ScalarDType::C64 => ScalarDType::C64,
            ScalarDType::C128 => ScalarDType::C128,
            ScalarDType::C256 => ScalarDType::C256,
            ScalarDType::I8
            | ScalarDType::U8
            | ScalarDType::I16
            | ScalarDType::U16
            | ScalarDType::QInt8
            | ScalarDType::QUInt8 => ScalarDType::I32,
            ScalarDType::I32
            | ScalarDType::U32
            | ScalarDType::I64
            | ScalarDType::U64
            | ScalarDType::QInt32 => ScalarDType::I64,
            ScalarDType::I128 => ScalarDType::I128,
            ScalarDType::U128 => ScalarDType::U128,
            _ => ScalarDType::F32,
        }
    }

    pub const fn default_reduce_accum(input: ScalarDType) -> ScalarDType {
        match input {
            ScalarDType::Bool | ScalarDType::U8 | ScalarDType::U16 | ScalarDType::U32 | ScalarDType::QUInt8 => {
                ScalarDType::U64
            }
            ScalarDType::I8
            | ScalarDType::I16
            | ScalarDType::I32
            | ScalarDType::I64
            | ScalarDType::QInt8
            | ScalarDType::QInt32 => ScalarDType::I64,
            ScalarDType::U64 => ScalarDType::U64,
            ScalarDType::U128 => ScalarDType::U128,
            ScalarDType::I128 => ScalarDType::I128,
            ScalarDType::F64 => ScalarDType::F64,
            ScalarDType::F128 => ScalarDType::F128,
            ScalarDType::BC32 | ScalarDType::C32 | ScalarDType::C64 => ScalarDType::C64,
            ScalarDType::C128 => ScalarDType::C128,
            ScalarDType::C256 => ScalarDType::C256,
            _ => ScalarDType::F32,
        }
    }

    /// Deterministic dense binary type promotion (PyTorch/NumPy lattice; rejects `I64+U64`, `I128+U128`, `F8E8M0FNU`, cross-FP8, and mixed affine-quant).
    pub const fn promote_dense(
        lhs: ScalarDType,
        rhs: ScalarDType,
    ) -> Result<ScalarDType, DTypeFormatError> {
        if lhs as u8 == rhs as u8 {
            if matches!(lhs, ScalarDType::F8E8M0FNU) {
                return Err(DTypeFormatError::UnsupportedPromotion { lhs, rhs });
            }
            return Ok(lhs);
        }
        if matches!(lhs, ScalarDType::F8E8M0FNU) || matches!(rhs, ScalarDType::F8E8M0FNU) {
            return Err(DTypeFormatError::UnsupportedPromotion { lhs, rhs });
        }
        if lhs.is_quantized_affine() || rhs.is_quantized_affine() {
            return Err(DTypeFormatError::UnsupportedPromotion { lhs, rhs });
        }
        if lhs.is_float8() && rhs.is_float8() {
            return Err(DTypeFormatError::UnsupportedPromotion { lhs, rhs });
        }
        if matches!(lhs, ScalarDType::Bool) {
            return Ok(rhs);
        }
        if matches!(rhs, ScalarDType::Bool) {
            return Ok(lhs);
        }
        if matches!(lhs, ScalarDType::C256) || matches!(rhs, ScalarDType::C256) {
            return Ok(ScalarDType::C256);
        }
        if matches!(lhs, ScalarDType::C128) || matches!(rhs, ScalarDType::C128) {
            if matches!(lhs, ScalarDType::F128) || matches!(rhs, ScalarDType::F128) {
                return Ok(ScalarDType::C256);
            }
            return Ok(ScalarDType::C128);
        }
        if matches!(lhs, ScalarDType::C64) || matches!(rhs, ScalarDType::C64) {
            if matches!(lhs, ScalarDType::F128) || matches!(rhs, ScalarDType::F128) {
                return Ok(ScalarDType::C256);
            }
            if matches!(lhs, ScalarDType::F64) || matches!(rhs, ScalarDType::F64) {
                return Ok(ScalarDType::C128);
            }
            return Ok(ScalarDType::C64);
        }
        if matches!(lhs, ScalarDType::C32 | ScalarDType::BC32)
            || matches!(rhs, ScalarDType::C32 | ScalarDType::BC32)
        {
            if matches!(lhs, ScalarDType::F128) || matches!(rhs, ScalarDType::F128) {
                return Ok(ScalarDType::C256);
            }
            if matches!(lhs, ScalarDType::F64) || matches!(rhs, ScalarDType::F64) {
                return Ok(ScalarDType::C128);
            }
            if matches!(lhs, ScalarDType::BC32) || matches!(rhs, ScalarDType::BC32) {
                if matches!(lhs, ScalarDType::F32 | ScalarDType::F16 | ScalarDType::C32 | ScalarDType::TF32)
                    || matches!(rhs, ScalarDType::F32 | ScalarDType::F16 | ScalarDType::C32 | ScalarDType::TF32)
                {
                    return Ok(ScalarDType::C64);
                }
                return Ok(ScalarDType::BC32);
            }
            if matches!(lhs, ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::TF32)
                || matches!(rhs, ScalarDType::F32 | ScalarDType::BF16 | ScalarDType::TF32)
            {
                return Ok(ScalarDType::C64);
            }
            return Ok(ScalarDType::C32);
        }
        if matches!(lhs, ScalarDType::F128) || matches!(rhs, ScalarDType::F128) {
            return Ok(ScalarDType::F128);
        }
        if matches!(lhs, ScalarDType::F64) || matches!(rhs, ScalarDType::F64) {
            return Ok(ScalarDType::F64);
        }
        if matches!(lhs, ScalarDType::F32) || matches!(rhs, ScalarDType::F32) {
            return Ok(ScalarDType::F32);
        }
        if matches!(lhs, ScalarDType::TF32) || matches!(rhs, ScalarDType::TF32) {
            return Ok(ScalarDType::F32);
        }
        if (matches!(lhs, ScalarDType::F16) && matches!(rhs, ScalarDType::BF16))
            || (matches!(lhs, ScalarDType::BF16) && matches!(rhs, ScalarDType::F16))
        {
            return Ok(ScalarDType::F32);
        }
        if lhs.is_floating() || rhs.is_floating() {
            return match (lhs, rhs) {
                (ScalarDType::F16, _) | (_, ScalarDType::F16) => Ok(ScalarDType::F16),
                (ScalarDType::BF16, _) | (_, ScalarDType::BF16) => Ok(ScalarDType::BF16),
                _ => Ok(ScalarDType::F32),
            };
        }
        // Both are integer types.
        match (lhs, rhs) {
            (
                ScalarDType::U128,
                ScalarDType::I8 | ScalarDType::I16 | ScalarDType::I32 | ScalarDType::I64 | ScalarDType::I128,
            )
            | (
                ScalarDType::I8 | ScalarDType::I16 | ScalarDType::I32 | ScalarDType::I64 | ScalarDType::I128,
                ScalarDType::U128,
            ) => Err(DTypeFormatError::UnsupportedPromotion { lhs, rhs }),
            (ScalarDType::U128, _) | (_, ScalarDType::U128) => Ok(ScalarDType::U128),
            (ScalarDType::I128, _) | (_, ScalarDType::I128) => Ok(ScalarDType::I128),
            (ScalarDType::U64, ScalarDType::I8 | ScalarDType::I16 | ScalarDType::I32 | ScalarDType::I64)
            | (ScalarDType::I8 | ScalarDType::I16 | ScalarDType::I32 | ScalarDType::I64, ScalarDType::U64) => {
                Err(DTypeFormatError::UnsupportedPromotion { lhs, rhs })
            }
            (ScalarDType::U64, _) | (_, ScalarDType::U64) => Ok(ScalarDType::U64),
            (ScalarDType::I64, _) | (_, ScalarDType::I64) => Ok(ScalarDType::I64),
            (ScalarDType::U32, ScalarDType::I8 | ScalarDType::I16 | ScalarDType::I32)
            | (ScalarDType::I8 | ScalarDType::I16 | ScalarDType::I32, ScalarDType::U32) => {
                Ok(ScalarDType::I64)
            }
            (ScalarDType::U32, _) | (_, ScalarDType::U32) => Ok(ScalarDType::U32),
            (ScalarDType::I32, _) | (_, ScalarDType::I32) => Ok(ScalarDType::I32),
            (ScalarDType::U16, ScalarDType::I8 | ScalarDType::I16)
            | (ScalarDType::I8 | ScalarDType::I16, ScalarDType::U16) => Ok(ScalarDType::I32),
            (ScalarDType::U16, _) | (_, ScalarDType::U16) => Ok(ScalarDType::U16),
            (ScalarDType::I16, _) | (_, ScalarDType::I16) => Ok(ScalarDType::I16),
            (ScalarDType::U8, ScalarDType::I8) | (ScalarDType::I8, ScalarDType::U8) => {
                Ok(ScalarDType::I16)
            }
            _ => Err(DTypeFormatError::UnsupportedPromotion { lhs, rhs }),
        }
    }

    pub const fn classify_cast(from: ScalarDType, to: ScalarDType) -> CastKind {
        if from as u8 == to as u8 {
            return CastKind::Identity;
        }
        if matches!(from, ScalarDType::F8E8M0FNU)
            || matches!(to, ScalarDType::F8E8M0FNU)
            || from.is_quantized_affine()
            || to.is_quantized_affine()
        {
            return CastKind::RequiresExplicitScale;
        }
        if from.is_complex() && !to.is_complex() {
            return CastKind::ComplexToReal;
        }
        if to.is_float8() && !from.is_float8() {
            return CastKind::RequiresExplicitScale;
        }
        if (from.is_integer() && (to.is_floating() || to.is_complex()))
            || ((from.is_floating() || from.is_complex()) && to.is_integer())
        {
            return CastKind::FloatIntBridge;
        }
        if from.is_integer() && to.is_integer() {
            if from.is_signed() != to.is_signed() {
                if !from.is_signed() && to.is_signed() && to.byte_size() > from.byte_size() {
                    return CastKind::Lossless;
                }
                return CastKind::SignChange;
            }
            return if to.byte_size() > from.byte_size() {
                CastKind::Lossless
            } else {
                CastKind::Narrowing
            };
        }
        if matches!(from, ScalarDType::Bool) {
            return CastKind::Lossless;
        }
        if matches!(to, ScalarDType::Bool) {
            return CastKind::Narrowing;
        }
        match (from, to) {
            (
                ScalarDType::F16,
                ScalarDType::F32
                | ScalarDType::F64
                | ScalarDType::F128
                | ScalarDType::C32
                | ScalarDType::C64
                | ScalarDType::C128
                | ScalarDType::C256,
            ) => CastKind::Lossless,
            (
                ScalarDType::BF16 | ScalarDType::TF32,
                ScalarDType::F32
                | ScalarDType::F64
                | ScalarDType::F128
                | ScalarDType::BC32
                | ScalarDType::C64
                | ScalarDType::C128
                | ScalarDType::C256,
            ) => CastKind::Lossless,
            (
                ScalarDType::F32 | ScalarDType::C32 | ScalarDType::BC32,
                ScalarDType::F64 | ScalarDType::F128 | ScalarDType::C64 | ScalarDType::C128 | ScalarDType::C256,
            ) => CastKind::Lossless,
            (
                ScalarDType::F64 | ScalarDType::C64,
                ScalarDType::F128 | ScalarDType::C128 | ScalarDType::C256,
            ) => CastKind::Lossless,
            (ScalarDType::F128 | ScalarDType::C128, ScalarDType::C256) => CastKind::Lossless,
            (f, ScalarDType::F32 | ScalarDType::F64 | ScalarDType::F128) if f.is_float8() => {
                CastKind::Lossless
            }
            _ => CastKind::Narrowing,
        }
    }

    pub fn from_name(name: &str) -> Option<ScalarDType> {
        match name {
            "bool" => Some(ScalarDType::Bool),
            "u8" | "uint8" => Some(ScalarDType::U8),
            "i8" | "int8" => Some(ScalarDType::I8),
            "u16" | "uint16" => Some(ScalarDType::U16),
            "i16" | "int16" => Some(ScalarDType::I16),
            "u32" | "uint32" => Some(ScalarDType::U32),
            "i32" | "int32" => Some(ScalarDType::I32),
            "u64" | "uint64" => Some(ScalarDType::U64),
            "i64" | "int64" => Some(ScalarDType::I64),
            "u128" | "uint128" => Some(ScalarDType::U128),
            "i128" | "int128" => Some(ScalarDType::I128),
            "qint8" => Some(ScalarDType::QInt8),
            "quint8" => Some(ScalarDType::QUInt8),
            "qint32" => Some(ScalarDType::QInt32),
            "f16" | "float16" | "half" => Some(ScalarDType::F16),
            "bf16" | "bfloat16" => Some(ScalarDType::BF16),
            "tf32" | "tfloat32" => Some(ScalarDType::TF32),
            "f32" | "float32" | "float" => Some(ScalarDType::F32),
            "f64" | "float64" | "double" => Some(ScalarDType::F64),
            "f128" | "float128" | "quad" => Some(ScalarDType::F128),
            "f8e4m3fn" | "float8_e4m3fn" => Some(ScalarDType::F8E4M3FN),
            "f8e5m2" | "float8_e5m2" => Some(ScalarDType::F8E5M2),
            "f8e4m3fnuz" | "float8_e4m3fnuz" => Some(ScalarDType::F8E4M3FNUZ),
            "f8e5m2fnuz" | "float8_e5m2fnuz" => Some(ScalarDType::F8E5M2FNUZ),
            "f8e8m0fnu" | "float8_e8m0fnu" => Some(ScalarDType::F8E8M0FNU),
            "f8e5m3fnu" | "float8_e5m3fnu" => Some(ScalarDType::F8E5M3FNU),
            "f8e3m4" | "float8_e3m4" => Some(ScalarDType::F8E3M4),
            "f8e4m3" | "float8_e4m3" => Some(ScalarDType::F8E4M3),
            "f8e4m3b11fnuz" | "float8_e4m3b11fnuz" => Some(ScalarDType::F8E4M3B11FNUZ),
            "bc32" | "bcomplex32" | "c32_bf16" => Some(ScalarDType::BC32),
            "c32" | "complex32" | "chalf" => Some(ScalarDType::C32),
            "c64" | "complex64" | "cfloat" => Some(ScalarDType::C64),
            "c128" | "complex128" | "cdouble" => Some(ScalarDType::C128),
            "c256" | "complex256" | "cquad" => Some(ScalarDType::C256),
            _ => None,
        }
    }

    pub const fn canonical_name(dtype: ScalarDType) -> &'static str {
        match dtype {
            ScalarDType::Bool => "bool",
            ScalarDType::U8 => "uint8",
            ScalarDType::I8 => "int8",
            ScalarDType::U16 => "uint16",
            ScalarDType::I16 => "int16",
            ScalarDType::U32 => "uint32",
            ScalarDType::I32 => "int32",
            ScalarDType::U64 => "uint64",
            ScalarDType::I64 => "int64",
            ScalarDType::U128 => "uint128",
            ScalarDType::I128 => "int128",
            ScalarDType::QInt8 => "qint8",
            ScalarDType::QUInt8 => "quint8",
            ScalarDType::QInt32 => "qint32",
            ScalarDType::F16 => "float16",
            ScalarDType::BF16 => "bfloat16",
            ScalarDType::TF32 => "tfloat32",
            ScalarDType::F32 => "float32",
            ScalarDType::F64 => "float64",
            ScalarDType::F128 => "float128",
            ScalarDType::F8E4M3FN => "float8_e4m3fn",
            ScalarDType::F8E5M2 => "float8_e5m2",
            ScalarDType::F8E4M3FNUZ => "float8_e4m3fnuz",
            ScalarDType::F8E5M2FNUZ => "float8_e5m2fnuz",
            ScalarDType::F8E8M0FNU => "float8_e8m0fnu",
            ScalarDType::F8E5M3FNU => "float8_e5m3fnu",
            ScalarDType::F8E3M4 => "float8_e3m4",
            ScalarDType::F8E4M3 => "float8_e4m3",
            ScalarDType::F8E4M3B11FNUZ => "float8_e4m3b11fnuz",
            ScalarDType::BC32 => "bcomplex32",
            ScalarDType::C32 => "complex32",
            ScalarDType::C64 => "complex64",
            ScalarDType::C128 => "complex128",
            ScalarDType::C256 => "complex256",
        }
    }
}

/// Errors produced by `format.rs` validation, promotion, and byte-size calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DTypeFormatError {
    UnknownDTypeTag(u32),
    UnknownStorageFormatTag(u32),
    InvalidCompactFloatSpec(u32),
    UnsupportedPromotion {
        lhs: ScalarDType,
        rhs: ScalarDType,
    },
    SubByteNotByteAddressable(CompactFloatSpec),
    NonDenseFormat(SynopStorageFormatTag),
    ByteSizeOverflow {
        numel: u64,
    },
    UnalignedSubByteCount {
        numel: u64,
        align_elems: u64,
    },
    InvalidCustomQuantId(u16),
    UnregisteredCustomQuant(u16),
}

impl fmt::Display for DTypeFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownDTypeTag(t) => write!(f, "unknown SynopDTypeTag: {t}"),
            Self::UnknownStorageFormatTag(t) => write!(f, "unknown SynopStorageFormatTag: {t}"),
            Self::InvalidCompactFloatSpec(raw) => {
                write!(f, "invalid CompactFloatSpec raw bits: 0x{raw:08X}")
            }
            Self::UnsupportedPromotion { lhs, rhs } => {
                write!(f, "unsupported dense promotion between {lhs:?} and {rhs:?}")
            }
            Self::SubByteNotByteAddressable(spec) => {
                write!(
                    f,
                    "sub-byte CustomFloat ({} bits) is not byte-addressable",
                    spec.total_bits()
                )
            }
            Self::NonDenseFormat(tag) => {
                write!(f, "expected dense StorageFormat, found tag {}", tag.raw())
            }
            Self::ByteSizeOverflow { numel } => {
                write!(f, "byte size overflow for numel={numel}")
            }
            Self::UnalignedSubByteCount { numel, align_elems } => {
                write!(
                    f,
                    "element count {numel} is not a multiple of alignment {align_elems}"
                )
            }
            Self::InvalidCustomQuantId(raw) => {
                write!(f, "invalid CustomQuantId: 0x{raw:04X} (expected OOT 0x8001..=0xFFFF)")
            }
            Self::UnregisteredCustomQuant(raw) => {
                write!(f, "unregistered CustomQuantId: 0x{raw:04X}")
            }
        }
    }
}

impl core::error::Error for DTypeFormatError {}
