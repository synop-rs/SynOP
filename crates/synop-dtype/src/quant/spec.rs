//! Module `006`: Quantization scheme IDs, block specs, G1-Q1 alignment guard, and stateless amax calculator.

use core::fmt;

use crate::format::{CompactFloatSpec, ScalarDType};
use crate::fp8::{Fp8Codec, F8E4M3FN, F8E8M0FNU};
use crate::softfloat::{FloatSpec, RoundingMode};

/// 26-variant 2-byte quantization scheme identifier (`NonZero` niche: `0 = INVALID`).
#[repr(u16)]
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantScheme {
    // [1..=31] GGUF Inline Super-Block Family (007 + extended_llm)
    GgufQ4_0 = 1,
    GgufQ8_0 = 2,
    GgufQ4_K = 3,
    GgufQ5_K = 4,
    GgufQ6_K = 5,
    GgufIq2Xxs = 6,
    GgufIq4Nl = 7,
    GgufQ4_1 = 8,
    GgufQ2_K = 9,
    GgufQ3_K = 10,
    GgufIq4Xs = 11,
    GgufIq3Xxs = 12,
    GgufIq1S = 13,

    // [32..=63] OCP MX & NVIDIA FP4 Split-Scale Family (008)
    Mxfp4E2M1 = 32,
    Nvfp4E2M1 = 33,
    Mxfp6E2M3 = 34,
    Mxfp6E3M2 = 35,
    Mxfp8E4M3 = 36,
    Mxfp8E5M2 = 37,

    // [64..=95] Weight-Only, HQQ & Ternary Quant Family (009 + extended_llm)
    Nf4 = 64,
    AwqInt4 = 65,
    GptqInt4 = 66,
    BitNet158 = 67,
    BnbFp4 = 68,
    HqqInt4 = 69,
    HqqInt2 = 70,
}

impl QuantScheme {
    /// All 26 quantization schemes in canonical order.
    pub const ALL: &'static [Self] = &[
        Self::GgufQ4_0,
        Self::GgufQ8_0,
        Self::GgufQ4_K,
        Self::GgufQ5_K,
        Self::GgufQ6_K,
        Self::GgufIq2Xxs,
        Self::GgufIq4Nl,
        Self::GgufQ4_1,
        Self::GgufQ2_K,
        Self::GgufQ3_K,
        Self::GgufIq4Xs,
        Self::GgufIq3Xxs,
        Self::GgufIq1S,
        Self::Mxfp4E2M1,
        Self::Nvfp4E2M1,
        Self::Mxfp6E2M3,
        Self::Mxfp6E3M2,
        Self::Mxfp8E4M3,
        Self::Mxfp8E5M2,
        Self::Nf4,
        Self::AwqInt4,
        Self::GptqInt4,
        Self::BitNet158,
        Self::BnbFp4,
        Self::HqqInt4,
        Self::HqqInt2,
    ];

    pub const fn from_abi_u16(raw: u16) -> Result<Self, QuantSpecError> {
        match raw {
            1 => Ok(Self::GgufQ4_0),
            2 => Ok(Self::GgufQ8_0),
            3 => Ok(Self::GgufQ4_K),
            4 => Ok(Self::GgufQ5_K),
            5 => Ok(Self::GgufQ6_K),
            6 => Ok(Self::GgufIq2Xxs),
            7 => Ok(Self::GgufIq4Nl),
            8 => Ok(Self::GgufQ4_1),
            9 => Ok(Self::GgufQ2_K),
            10 => Ok(Self::GgufQ3_K),
            11 => Ok(Self::GgufIq4Xs),
            12 => Ok(Self::GgufIq3Xxs),
            13 => Ok(Self::GgufIq1S),
            32 => Ok(Self::Mxfp4E2M1),
            33 => Ok(Self::Nvfp4E2M1),
            34 => Ok(Self::Mxfp6E2M3),
            35 => Ok(Self::Mxfp6E3M2),
            36 => Ok(Self::Mxfp8E4M3),
            37 => Ok(Self::Mxfp8E5M2),
            64 => Ok(Self::Nf4),
            65 => Ok(Self::AwqInt4),
            66 => Ok(Self::GptqInt4),
            67 => Ok(Self::BitNet158),
            68 => Ok(Self::BnbFp4),
            69 => Ok(Self::HqqInt4),
            70 => Ok(Self::HqqInt2),
            other => Err(QuantSpecError::UnknownQuantScheme(other)),
        }
    }

    pub const fn abi_u16(self) -> u16 {
        self as u16
    }

    pub const fn block_spec(self) -> QuantBlockSpec {
        QuantBlockSpec::from_scheme(self)
    }
}

/// Separation of scale storage relative to the quantized payload buffer.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaleStorageMode {
    /// Unscaled sub-byte packing (`PackedSubByte`).
    Unscaled = 0,
    /// Scales stored inline inside each wire block (all 7 GGUF schemes).
    InlineInBlock = 1,
    /// Single separate scale buffer (OCP MX, AWQ, GPTQ, BitNet158).
    SplitScaleBuffer = 2,
    /// Two-level separate scales (NVFP4 `E4M3FN` + `F32`, NF4 double-quant).
    SplitTwoLevel = 3,
}

/// Granularity at which quantization scales are computed and applied (`8B`, `align(4)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaleGranularity {
    None,
    PerTensor,
    PerChannel { axis: u8 },
    PerGroup { group_size: u32 },
    MicroScaling { block_size: u16 },
    TwoLevelNvfp4 { local_block_size: u16 },
    Block2D { rows: u16, cols: u16 },
}

/// Complete static geometry and scale-storage descriptor for a quantized or packed format (`32B`, `align(4)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct QuantBlockSpec {
    pub scheme: Option<QuantScheme>,
    pub elem_spec: Option<CompactFloatSpec>,
    pub block_elements: u32,
    pub data_block_bytes: u32,
    pub alignment_bytes: u16,
    pub scale_granularity: ScaleGranularity,
    pub scale_storage: ScaleStorageMode,
    pub scale_dtype: Option<ScalarDType>,
    pub secondary_scale_dtype: Option<ScalarDType>,
    pub has_zero_point: bool,
    pub supports_qat_ste: bool,
}

const fn compact_preset(spec: FloatSpec) -> CompactFloatSpec {
    match CompactFloatSpec::from_spec(spec) {
        Ok(c) => c,
        Err(_) => panic!("invalid builtin FloatSpec preset"),
    }
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl QuantBlockSpec {
    pub const fn from_scheme(scheme: QuantScheme) -> Self {
        match scheme {
            QuantScheme::GgufQ4_0 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 32,
                data_block_bytes: 18,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 32 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: false,
            },
            QuantScheme::GgufQ8_0 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 32,
                data_block_bytes: 34,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 32 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::GgufQ4_K => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 144,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 32 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: Some(ScalarDType::U8),
                has_zero_point: true,
                supports_qat_ste: false,
            },
            QuantScheme::GgufQ5_K => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 176,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 32 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: Some(ScalarDType::U8),
                has_zero_point: true,
                supports_qat_ste: false,
            },
            QuantScheme::GgufQ6_K => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 210,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 16 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: Some(ScalarDType::I8),
                has_zero_point: false,
                supports_qat_ste: false,
            },
            QuantScheme::GgufIq2Xxs => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 66,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 32 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: false,
            },
            QuantScheme::GgufIq4Nl => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 32,
                data_block_bytes: 18,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 32 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: false,
            },
            QuantScheme::Mxfp4E2M1 => Self {
                scheme: Some(scheme),
                elem_spec: Some(compact_preset(FloatSpec::FP4_E2M1FN)),
                block_elements: 32,
                data_block_bytes: 16,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::MicroScaling { block_size: 32 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F8E8M0FNU),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::Nvfp4E2M1 => Self {
                scheme: Some(scheme),
                elem_spec: Some(compact_preset(FloatSpec::FP4_E2M1FN)),
                block_elements: 16,
                data_block_bytes: 8,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::TwoLevelNvfp4 {
                    local_block_size: 16,
                },
                scale_storage: ScaleStorageMode::SplitTwoLevel,
                scale_dtype: Some(ScalarDType::F8E4M3FN),
                secondary_scale_dtype: Some(ScalarDType::F32),
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::Mxfp6E2M3 => Self {
                scheme: Some(scheme),
                elem_spec: Some(compact_preset(FloatSpec::FP6_E2M3FN)),
                block_elements: 32,
                data_block_bytes: 24,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::MicroScaling { block_size: 32 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F8E8M0FNU),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::Mxfp6E3M2 => Self {
                scheme: Some(scheme),
                elem_spec: Some(compact_preset(FloatSpec::FP6_E3M2FN)),
                block_elements: 32,
                data_block_bytes: 24,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::MicroScaling { block_size: 32 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F8E8M0FNU),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::Mxfp8E4M3 => Self {
                scheme: Some(scheme),
                elem_spec: Some(compact_preset(FloatSpec::F8_E4M3FN)),
                block_elements: 32,
                data_block_bytes: 32,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::MicroScaling { block_size: 32 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F8E8M0FNU),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::Mxfp8E5M2 => Self {
                scheme: Some(scheme),
                elem_spec: Some(compact_preset(FloatSpec::F8_E5M2)),
                block_elements: 32,
                data_block_bytes: 32,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::MicroScaling { block_size: 32 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F8E8M0FNU),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::Nf4 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 64,
                data_block_bytes: 32,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 64 },
                scale_storage: ScaleStorageMode::SplitTwoLevel,
                scale_dtype: Some(ScalarDType::F8E4M3FN),
                secondary_scale_dtype: Some(ScalarDType::F32),
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::AwqInt4 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 128,
                data_block_bytes: 64,
                alignment_bytes: 4,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 128 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: true,
                supports_qat_ste: false,
            },
            QuantScheme::GptqInt4 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 128,
                data_block_bytes: 64,
                alignment_bytes: 4,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 128 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: true,
                supports_qat_ste: false,
            },
            QuantScheme::BitNet158 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 128,
                data_block_bytes: 32,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 128 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F32),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::GgufQ4_1 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 32,
                data_block_bytes: 20,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 32 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: true,
                supports_qat_ste: false,
            },
            QuantScheme::GgufQ2_K => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 84,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 16 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: Some(ScalarDType::U8),
                has_zero_point: true,
                supports_qat_ste: false,
            },
            QuantScheme::GgufQ3_K => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 110,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 16 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: Some(ScalarDType::U8),
                has_zero_point: false,
                supports_qat_ste: false,
            },
            QuantScheme::GgufIq4Xs => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 136,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 32 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: Some(ScalarDType::U8),
                has_zero_point: false,
                supports_qat_ste: false,
            },
            QuantScheme::GgufIq3Xxs => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 98,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 256 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: false,
            },
            QuantScheme::GgufIq1S => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 256,
                data_block_bytes: 50,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 8 },
                scale_storage: ScaleStorageMode::InlineInBlock,
                scale_dtype: Some(ScalarDType::F16),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: false,
            },
            QuantScheme::BnbFp4 => Self {
                scheme: Some(scheme),
                elem_spec: Some(compact_preset(FloatSpec::FP4_E2M1FN)),
                block_elements: 64,
                data_block_bytes: 32,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 64 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F32),
                secondary_scale_dtype: None,
                has_zero_point: false,
                supports_qat_ste: true,
            },
            QuantScheme::HqqInt4 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 64,
                data_block_bytes: 32,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 64 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F32),
                secondary_scale_dtype: None,
                has_zero_point: true,
                supports_qat_ste: true,
            },
            QuantScheme::HqqInt2 => Self {
                scheme: Some(scheme),
                elem_spec: None,
                block_elements: 64,
                data_block_bytes: 16,
                alignment_bytes: 1,
                scale_granularity: ScaleGranularity::PerGroup { group_size: 64 },
                scale_storage: ScaleStorageMode::SplitScaleBuffer,
                scale_dtype: Some(ScalarDType::F32),
                secondary_scale_dtype: None,
                has_zero_point: true,
                supports_qat_ste: true,
            },
        }
    }

    /// Constructs a `QuantBlockSpec` for an unscaled sub-byte packed float stream (`1 <= w <= 7`).
    pub const fn for_packed_subbyte(spec: CompactFloatSpec) -> Self {
        let w = spec.total_bits() as u32;
        let g = gcd_u32(w, 8);
        let group_elems = 8 / g;
        let group_bytes = w / g;
        Self {
            scheme: None,
            elem_spec: Some(spec),
            block_elements: group_elems,
            data_block_bytes: group_bytes,
            alignment_bytes: 1,
            scale_granularity: ScaleGranularity::None,
            scale_storage: ScaleStorageMode::Unscaled,
            scale_dtype: None,
            secondary_scale_dtype: None,
            has_zero_point: false,
            supports_qat_ste: true,
        }
    }

    pub const fn checked_block_count(&self, numel: u64) -> Result<u64, QuantSpecError> {
        let blk = self.block_elements as u64;
        if blk == 0 || numel % blk != 0 {
            return Err(QuantSpecError::UnalignedInnerDim {
                inner_dim: numel,
                block_elements: self.block_elements,
            });
        }
        Ok(numel / blk)
    }

    pub const fn checked_data_byte_size(&self, numel: u64) -> Result<u64, QuantSpecError> {
        let blocks = match self.checked_block_count(numel) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        match blocks.checked_mul(self.data_block_bytes as u64) {
            Some(bytes) => Ok(bytes),
            None => Err(QuantSpecError::ByteSizeOverflow { numel }),
        }
    }

    pub const fn checked_scale_count(&self, numel: u64) -> Result<u64, QuantSpecError> {
        match self.scale_storage {
            ScaleStorageMode::Unscaled | ScaleStorageMode::InlineInBlock => Ok(0),
            ScaleStorageMode::SplitScaleBuffer | ScaleStorageMode::SplitTwoLevel => {
                self.checked_block_count(numel)
            }
        }
    }

    pub const fn checked_scale_byte_size(&self, numel: u64) -> Result<u64, QuantSpecError> {
        let count = match self.checked_scale_count(numel) {
            Ok(c) => c,
            Err(e) => return Err(e),
        };
        if count == 0 {
            return Ok(0);
        }
        let elem_bytes = match self.scale_dtype {
            Some(dt) => dt.byte_size() as u64,
            None => 0,
        };
        match count.checked_mul(elem_bytes) {
            Some(bytes) => Ok(bytes),
            None => Err(QuantSpecError::ByteSizeOverflow { numel }),
        }
    }
}

/// Frozen Decision G1-Q1 slice fallback policy for block-quantized tensors.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SliceFallbackPolicy {
    RequireZeroCopy = 0,
    ExplicitLazyDequant = 1,
}

/// Result of validating a slice `[inner_offset, inner_offset + inner_len)` against a [`QuantBlockSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SliceAlignmentVerdict {
    ZeroCopyAligned {
        start_block: u64,
        num_blocks: u64,
        data_byte_offset: u64,
    },
    RequiresLazyDequant {
        covering_start_block: u64,
        covering_blocks: u64,
        elem_trim_left: u32,
        elem_trim_right: u32,
    },
}

/// Frozen Decision G1-Q1 guard preventing silent dequant-OOM on unaligned block slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlockAlignmentGuard;

impl BlockAlignmentGuard {
    pub const fn validate_inner_dim(
        spec: &QuantBlockSpec,
        inner_dim: u64,
    ) -> Result<(), QuantSpecError> {
        let blk = spec.block_elements as u64;
        if blk == 0 || inner_dim % blk != 0 {
            return Err(QuantSpecError::UnalignedInnerDim {
                inner_dim,
                block_elements: spec.block_elements,
            });
        }
        Ok(())
    }

    pub const fn validate_slice(
        spec: &QuantBlockSpec,
        inner_offset: u64,
        inner_len: u64,
        policy: SliceFallbackPolicy,
    ) -> Result<SliceAlignmentVerdict, QuantSpecError> {
        let blk = spec.block_elements as u64;
        if blk == 0 {
            return Err(QuantSpecError::UnalignedBlockSlice {
                inner_offset,
                inner_len,
                block_elements: spec.block_elements,
            });
        }
        let end = match inner_offset.checked_add(inner_len) {
            Some(v) => v,
            None => {
                return Err(QuantSpecError::ByteSizeOverflow {
                    numel: inner_offset,
                });
            }
        };
        if inner_offset % blk == 0 && inner_len % blk == 0 {
            let start_block = inner_offset / blk;
            let num_blocks = inner_len / blk;
            let data_byte_offset = match start_block.checked_mul(spec.data_block_bytes as u64) {
                Some(b) => b,
                None => {
                    return Err(QuantSpecError::ByteSizeOverflow {
                        numel: inner_offset,
                    });
                }
            };
            return Ok(SliceAlignmentVerdict::ZeroCopyAligned {
                start_block,
                num_blocks,
                data_byte_offset,
            });
        }
        match policy {
            SliceFallbackPolicy::RequireZeroCopy => Err(QuantSpecError::UnalignedBlockSlice {
                inner_offset,
                inner_len,
                block_elements: spec.block_elements,
            }),
            SliceFallbackPolicy::ExplicitLazyDequant => {
                if inner_len == 0 {
                    let covering_start_block = inner_offset / blk;
                    return Ok(SliceAlignmentVerdict::RequiresLazyDequant {
                        covering_start_block,
                        covering_blocks: 0,
                        elem_trim_left: 0,
                        elem_trim_right: 0,
                    });
                }
                let covering_start_block = inner_offset / blk;
                let covering_end_block = (end - 1) / blk + 1;
                let covering_blocks = covering_end_block - covering_start_block;
                let elem_trim_left = (inner_offset - covering_start_block * blk) as u32;
                let elem_trim_right = (covering_end_block * blk - end) as u32;
                Ok(SliceAlignmentVerdict::RequiresLazyDequant {
                    covering_start_block,
                    covering_blocks,
                    elem_trim_left,
                    elem_trim_right,
                })
            }
        }
    }

    pub const fn validate_buffer_len(
        spec: &QuantBlockSpec,
        numel: u64,
        data_bytes: usize,
        scale_bytes: usize,
    ) -> Result<(), QuantSpecError> {
        let req_data = match spec.checked_data_byte_size(numel) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        if req_data > usize::MAX as u64 {
            return Err(QuantSpecError::ByteSizeOverflow { numel });
        }
        let req_data_usize = req_data as usize;
        if data_bytes < req_data_usize {
            return Err(QuantSpecError::BufferTooSmall {
                kind: "data",
                required: req_data_usize,
                actual: data_bytes,
            });
        }
        let req_scale = match spec.checked_scale_byte_size(numel) {
            Ok(b) => b,
            Err(e) => return Err(e),
        };
        if req_scale > usize::MAX as u64 {
            return Err(QuantSpecError::ByteSizeOverflow { numel });
        }
        let req_scale_usize = req_scale as usize;
        if scale_bytes < req_scale_usize {
            return Err(QuantSpecError::BufferTooSmall {
                kind: "scale",
                required: req_scale_usize,
                actual: scale_bytes,
            });
        }
        Ok(())
    }
}

/// Reduction algorithm over a delayed-scaling `amax` history ring.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AmaxComputeAlgo {
    Max = 0,
    MostRecent = 1,
    ExponentialMovingAvg = 2,
}

/// Stateless FP8 / MX / NVFP4 amax-to-scale calculator (history ring owned by L3a/L4 `StateBank`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DelayedAmaxCalculator;

impl DelayedAmaxCalculator {
    pub fn reduce_amax_history(
        history: &[f32],
        algo: AmaxComputeAlgo,
        ema_decay: f32,
    ) -> Result<f32, QuantSpecError> {
        if history.is_empty() {
            return Err(QuantSpecError::EmptyAmaxHistory);
        }
        for &v in history {
            if !v.is_finite() || v < 0.0 {
                return Err(QuantSpecError::NonFiniteAmax);
            }
        }
        match algo {
            AmaxComputeAlgo::Max => {
                let mut m = 0.0f32;
                for &v in history {
                    if v > m {
                        m = v;
                    }
                }
                Ok(m)
            }
            AmaxComputeAlgo::MostRecent => Ok(history[history.len() - 1]),
            AmaxComputeAlgo::ExponentialMovingAvg => {
                if !ema_decay.is_finite() || !(0.0..=1.0).contains(&ema_decay) {
                    return Err(QuantSpecError::NonFiniteAmax);
                }
                let mut acc = history[0];
                let one_minus = 1.0 - ema_decay;
                for &v in &history[1..] {
                    acc = ema_decay * acc + one_minus * v;
                }
                Ok(acc)
            }
        }
    }

    /// Computes FP8 delayed scale `s = max_finite(target) / (amax * 2^margin_exp2)` without `libm`.
    pub fn compute_fp8_scale(
        amax: f32,
        target_dtype: ScalarDType,
        margin_exp2: i32,
    ) -> Result<f32, QuantSpecError> {
        if !amax.is_finite() || amax < 0.0 {
            return Err(QuantSpecError::NonFiniteAmax);
        }
        let target_max = match target_dtype {
            ScalarDType::F8E4M3FN => 448.0f32,
            ScalarDType::F8E5M2 => 57344.0f32,
            ScalarDType::F8E3M4 => 15.5f32,
            ScalarDType::F8E4M3 => 240.0f32,
            ScalarDType::F8E4M3FNUZ => 240.0f32,
            ScalarDType::F8E5M2FNUZ => 57344.0f32,
            ScalarDType::F8E4M3B11FNUZ => 30.0f32,
            ScalarDType::F8E5M3FNU => 122_880.0f32,
            other => return Err(QuantSpecError::UnsupportedScaleTarget(other)),
        };
        if amax == 0.0 {
            return Ok(1.0);
        }
        let factor = ldexp_f32(1.0, -margin_exp2);
        let scale = (target_max / amax) * factor;
        if !scale.is_finite() || scale == 0.0 {
            Ok(f32::MAX)
        } else {
            Ok(scale)
        }
    }

    /// Computes OCP MX `F8E8M0FNU` shared block exponent from `block_amax` and element `FloatSpec`.
    pub fn compute_e8m0_block_scale(
        block_amax: f32,
        elem_spec: FloatSpec,
    ) -> Result<F8E8M0FNU, QuantSpecError> {
        if block_amax.is_nan() {
            return Ok(F8E8M0FNU::NAN);
        }
        if !block_amax.is_finite() || block_amax < 0.0 {
            return Err(QuantSpecError::NonFiniteAmax);
        }
        if block_amax == 0.0 {
            return Ok(F8E8M0FNU::ZERO_EXPONENT_MIN);
        }
        let max_exp = match elem_spec.limits() {
            Ok(l) => l.max_exponent,
            Err(_) => return Err(QuantSpecError::NonFiniteAmax),
        };
        let bits = block_amax.to_bits();
        let amax_exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let target_exp = (amax_exp - max_exp).clamp(-127, 127) as i16;
        Ok(F8E8M0FNU::from_unbiased_exp(target_exp))
    }

    /// Computes NVIDIA NVFP4 two-level scales `(s_global: f32, s_block: F8E4M3FN)`.
    pub fn compute_nvfp4_two_level_scales(
        tensor_amax: f32,
        block_amax: f32,
    ) -> Result<(f32, F8E4M3FN), QuantSpecError> {
        if !tensor_amax.is_finite() || tensor_amax < 0.0 || !block_amax.is_finite() || block_amax < 0.0
        {
            return Err(QuantSpecError::NonFiniteAmax);
        }
        const RANGE: f32 = 6.0 * 448.0; // 2688.0
        if tensor_amax == 0.0 {
            return Ok((1.0, F8E4M3FN::from_bits(0x00)));
        }
        let s_global = tensor_amax / RANGE;
        let raw_local = if s_global == 0.0 {
            0.0
        } else {
            block_amax / (6.0 * s_global)
        };
        let s_block = F8E4M3FN::encode_f32(raw_local, RoundingMode::NearestEven, 0);
        Ok((s_global, s_block))
    }
}

/// Pure-integer `x * 2^exp` without `libm`.
#[inline]
fn ldexp_f32(x: f32, exp: i32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let clamped = exp.clamp(-126, 127);
    let pow2 = f32::from_bits(((clamped + 127) as u32) << 23);
    x * pow2
}

/// Error returned by quantization spec, alignment guard, and amax operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantSpecError {
    UnknownQuantScheme(u16),
    UnalignedInnerDim {
        inner_dim: u64,
        block_elements: u32,
    },
    UnalignedBlockSlice {
        inner_offset: u64,
        inner_len: u64,
        block_elements: u32,
    },
    ByteSizeOverflow {
        numel: u64,
    },
    BufferTooSmall {
        kind: &'static str,
        required: usize,
        actual: usize,
    },
    NonFiniteAmax,
    UnsupportedScaleTarget(ScalarDType),
    EmptyAmaxHistory,
}

impl fmt::Display for QuantSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnknownQuantScheme(raw) => write!(f, "unknown QuantScheme ABI tag {raw}"),
            Self::UnalignedInnerDim {
                inner_dim,
                block_elements,
            } => write!(
                f,
                "inner dimension {inner_dim} is not aligned to block_elements {block_elements}"
            ),
            Self::UnalignedBlockSlice {
                inner_offset,
                inner_len,
                block_elements,
            } => write!(
                f,
                "unaligned block slice [{inner_offset}..+{inner_len}] for block_elements {block_elements}"
            ),
            Self::ByteSizeOverflow { numel } => {
                write!(f, "quantized byte size overflow for {numel} elements")
            }
            Self::BufferTooSmall {
                kind,
                required,
                actual,
            } => write!(
                f,
                "{kind} buffer too small: required {required} bytes, got {actual}"
            ),
            Self::NonFiniteAmax => write!(f, "non-finite or negative amax value"),
            Self::UnsupportedScaleTarget(dt) => {
                write!(f, "unsupported FP8 scale target dtype {dt:?}")
            }
            Self::EmptyAmaxHistory => write!(f, "amax history slice is empty"),
        }
    }
}

impl core::error::Error for QuantSpecError {}

// Gate 0 compile-time layout proofs.
const _: () = {
    assert!(core::mem::size_of::<QuantScheme>() == 2);
    assert!(core::mem::size_of::<Option<QuantScheme>>() == 2);
    assert!(core::mem::size_of::<ScaleStorageMode>() == 1);
    assert!(core::mem::size_of::<ScaleGranularity>() == 8);
    assert!(core::mem::align_of::<ScaleGranularity>() == 4);
    assert!(core::mem::size_of::<QuantBlockSpec>() == 32);
    assert!(core::mem::align_of::<QuantBlockSpec>() == 4);
    assert!(core::mem::size_of::<SliceFallbackPolicy>() == 1);
    assert!(core::mem::size_of::<AmaxComputeAlgo>() == 1);
};
