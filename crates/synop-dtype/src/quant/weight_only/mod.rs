//! Module `009`: `QuantCodecPair`, 17-arm `QuantBlockRegistry`, NF4/AWQ/GPTQ/BitNet1.58, and `QuantizedDotF32`.

use core::fmt;

use crate::format::StorageFormat;
use crate::quant::extended_llm::{
    BnbFp4Codec, GgufIq1SCodec, GgufIq3XxsCodec, GgufIq4XsCodec, GgufQ2KCodec, GgufQ3KCodec,
    GgufQ4_1Codec, HqqInt2Codec, HqqInt4Codec,
};
use crate::quant::gguf::{
    GgufCodecError, GgufIq2XxsBlock, GgufIq4NlBlock, GgufQ4KBlock, GgufQ4_0Block, GgufQ5KBlock,
    GgufQ6KBlock, GgufQ8_0Block,
};
use crate::quant::microscaling::{
    MicroscalingError, Mxfp4Codec, Mxfp6E2M3Codec, Mxfp6E3M2Codec, Mxfp8E4M3Codec, Mxfp8E5M2Codec,
    Nvfp4TwoLevelCodec,
};
use crate::quant::spec::{QuantBlockSpec, QuantScheme, QuantSpecError, ScaleStorageMode};
use crate::softfloat::{Philox4x32, RoundingMode, SoftFloatError};

#[inline]
pub(super) fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline]
pub(super) fn round_f32_to_i32(x: f32, rnd: RoundingMode, salt: u64) -> i32 {
    if !x.is_finite() {
        return 0;
    }
    let clamped = x.clamp(-2_147_483_520.0, 2_147_483_520.0);
    match rnd {
        RoundingMode::TowardZero => clamped as i32,
        RoundingMode::TiesAway => {
            if clamped >= 0.0 {
                (clamped + 0.5) as i32
            } else {
                (clamped - 0.5) as i32
            }
        }
        RoundingMode::NearestEven | RoundingMode::RoundToOdd => {
            let floor_i = if clamped < 0.0 && clamped != (clamped as i32) as f32 {
                (clamped as i32) - 1
            } else {
                clamped as i32
            };
            let frac = clamped - floor_i as f32;
            if frac > 0.5 {
                floor_i.saturating_add(1)
            } else if frac < 0.5 {
                floor_i
            } else if matches!(rnd, RoundingMode::RoundToOdd) {
                if (floor_i & 1) == 0 {
                    floor_i.saturating_add(1)
                } else {
                    floor_i
                }
            } else if (floor_i & 1) != 0 {
                floor_i.saturating_add(1)
            } else {
                floor_i
            }
        }
        RoundingMode::Stochastic(key) => {
            let floor_i = if clamped < 0.0 && clamped != (clamped as i32) as f32 {
                (clamped as i32) - 1
            } else {
                clamped as i32
            };
            let frac = clamped - floor_i as f32;
            let u = Philox4x32::sample_unit_f32(key, salt);
            if u < frac {
                floor_i.saturating_add(1)
            } else {
                floor_i
            }
        }
    }
}

// ============================================================================
// 1. QuantCodecPair (dyn-compatible, fallible, Send + Sync)
// ============================================================================

pub trait QuantCodecPair: Send + Sync {
    fn storage_format(&self) -> StorageFormat;
    fn block_elements(&self) -> usize;
    fn block_bytes(&self) -> usize;
    fn scale_storage_mode(&self) -> ScaleStorageMode;
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError>;
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError>;
    fn encode_from_f32(
        &self,
        src: &[f32],
        dst: &mut [u8],
        s_out: &mut [f32],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError>;
    fn decode_to_f32(
        &self,
        src: &[u8],
        scale: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError>;
    fn dot_f32(
        &self,
        q_lhs: &[u8],
        lhs_scale: &[f32],
        rhs_f32: &[f32],
    ) -> Result<f32, QuantCodecError>;
}

// ============================================================================
// 2. QuantBlockRegistry (17-arm const fn static dispatch, 0 mutex, 0 .init_array)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantBlockRegistry;

impl QuantBlockRegistry {
    pub const ALL_SCHEMES: &'static [QuantScheme] = QuantScheme::ALL;

    pub const fn block_spec(scheme: QuantScheme) -> QuantBlockSpec {
        scheme.block_spec()
    }

    pub const fn codec(scheme: QuantScheme) -> &'static dyn QuantCodecPair {
        match scheme {
            QuantScheme::GgufQ4_0 => &GgufQ4_0Block::ZEROED,
            QuantScheme::GgufQ8_0 => &GgufQ8_0Block::ZEROED,
            QuantScheme::GgufQ4_K => &GgufQ4KBlock::ZEROED,
            QuantScheme::GgufQ5_K => &GgufQ5KBlock::ZEROED,
            QuantScheme::GgufQ6_K => &GgufQ6KBlock::ZEROED,
            QuantScheme::GgufIq2Xxs => &GgufIq2XxsBlock::ZEROED,
            QuantScheme::GgufIq4Nl => &GgufIq4NlBlock::ZEROED,
            QuantScheme::GgufQ4_1 => &GgufQ4_1Codec,
            QuantScheme::GgufQ2_K => &GgufQ2KCodec,
            QuantScheme::GgufQ3_K => &GgufQ3KCodec,
            QuantScheme::GgufIq4Xs => &GgufIq4XsCodec,
            QuantScheme::GgufIq3Xxs => &GgufIq3XxsCodec,
            QuantScheme::GgufIq1S => &GgufIq1SCodec,
            QuantScheme::Mxfp4E2M1 => &Mxfp4Codec,
            QuantScheme::Nvfp4E2M1 => &Nvfp4TwoLevelCodec,
            QuantScheme::Mxfp6E2M3 => &Mxfp6E2M3Codec,
            QuantScheme::Mxfp6E3M2 => &Mxfp6E3M2Codec,
            QuantScheme::Mxfp8E4M3 => &Mxfp8E4M3Codec,
            QuantScheme::Mxfp8E5M2 => &Mxfp8E5M2Codec,
            QuantScheme::Nf4 => &Nf4DoubleQuantCodec::DEFAULT,
            QuantScheme::AwqInt4 => &AwqInt4Codec::DEFAULT,
            QuantScheme::GptqInt4 => &GptqInt4Codec::DEFAULT_V2,
            QuantScheme::BitNet158 => &BitNet158Codec::DEFAULT_I2S,
            QuantScheme::BnbFp4 => &BnbFp4Codec,
            QuantScheme::HqqInt4 => &HqqInt4Codec,
            QuantScheme::HqqInt2 => &HqqInt2Codec,
        }
    }

    pub const fn checked_byte_size(scheme: QuantScheme, numel: u64) -> Result<u64, QuantCodecError> {
        match scheme.block_spec().checked_data_byte_size(numel) {
            Ok(b) => Ok(b),
            Err(e) => Err(QuantCodecError::Spec(e)),
        }
    }

    pub const fn checked_scale_buffer_bytes(
        scheme: QuantScheme,
        numel: u64,
    ) -> Result<u64, QuantCodecError> {
        match scheme.block_spec().checked_scale_byte_size(numel) {
            Ok(b) => Ok(b),
            Err(e) => Err(QuantCodecError::Spec(e)),
        }
    }

    pub const fn supports_symmetric_activation_codec(scheme: QuantScheme) -> bool {
        matches!(
            scheme,
            QuantScheme::GgufQ8_0
                | QuantScheme::Mxfp4E2M1
                | QuantScheme::Nvfp4E2M1
                | QuantScheme::Mxfp6E2M3
                | QuantScheme::Mxfp6E3M2
                | QuantScheme::Mxfp8E4M3
                | QuantScheme::Mxfp8E5M2
        )
    }

    pub fn from_name(name: &str) -> Option<QuantScheme> {
        match name {
            "gguf_q4_0" | "q4_0" => Some(QuantScheme::GgufQ4_0),
            "gguf_q8_0" | "q8_0" => Some(QuantScheme::GgufQ8_0),
            "gguf_q4_k" | "q4_k" | "q4_k_m" => Some(QuantScheme::GgufQ4_K),
            "gguf_q5_k" | "q5_k" | "q5_k_m" => Some(QuantScheme::GgufQ5_K),
            "gguf_q6_k" | "q6_k" => Some(QuantScheme::GgufQ6_K),
            "gguf_iq2_xxs" | "iq2_xxs" => Some(QuantScheme::GgufIq2Xxs),
            "gguf_iq4_nl" | "iq4_nl" => Some(QuantScheme::GgufIq4Nl),
            "gguf_q4_1" | "q4_1" => Some(QuantScheme::GgufQ4_1),
            "gguf_q2_k" | "q2_k" => Some(QuantScheme::GgufQ2_K),
            "gguf_q3_k" | "q3_k" | "q3_k_m" => Some(QuantScheme::GgufQ3_K),
            "gguf_iq4_xs" | "iq4_xs" => Some(QuantScheme::GgufIq4Xs),
            "gguf_iq3_xxs" | "iq3_xxs" => Some(QuantScheme::GgufIq3Xxs),
            "gguf_iq1_s" | "iq1_s" => Some(QuantScheme::GgufIq1S),
            "mxfp4" | "mxfp4_e2m1" => Some(QuantScheme::Mxfp4E2M1),
            "nvfp4" | "nvfp4_e2m1" => Some(QuantScheme::Nvfp4E2M1),
            "mxfp6_e2m3" => Some(QuantScheme::Mxfp6E2M3),
            "mxfp6_e3m2" => Some(QuantScheme::Mxfp6E3M2),
            "mxfp8_e4m3" => Some(QuantScheme::Mxfp8E4M3),
            "mxfp8_e5m2" => Some(QuantScheme::Mxfp8E5M2),
            "nf4" => Some(QuantScheme::Nf4),
            "awq_int4" | "awq" => Some(QuantScheme::AwqInt4),
            "gptq_int4" | "gptq" => Some(QuantScheme::GptqInt4),
            "bitnet158" | "bitnet_158" | "i2_s" => Some(QuantScheme::BitNet158),
            "bnb_fp4" | "fp4_absmax" => Some(QuantScheme::BnbFp4),
            "hqq_int4" | "hqq4" => Some(QuantScheme::HqqInt4),
            "hqq_int2" | "hqq2" => Some(QuantScheme::HqqInt2),
            _ => None,
        }
    }

    pub const fn canonical_name(scheme: QuantScheme) -> &'static str {
        match scheme {
            QuantScheme::GgufQ4_0 => "gguf_q4_0",
            QuantScheme::GgufQ8_0 => "gguf_q8_0",
            QuantScheme::GgufQ4_K => "gguf_q4_k",
            QuantScheme::GgufQ5_K => "gguf_q5_k",
            QuantScheme::GgufQ6_K => "gguf_q6_k",
            QuantScheme::GgufIq2Xxs => "gguf_iq2_xxs",
            QuantScheme::GgufIq4Nl => "gguf_iq4_nl",
            QuantScheme::GgufQ4_1 => "gguf_q4_1",
            QuantScheme::GgufQ2_K => "gguf_q2_k",
            QuantScheme::GgufQ3_K => "gguf_q3_k",
            QuantScheme::GgufIq4Xs => "gguf_iq4_xs",
            QuantScheme::GgufIq3Xxs => "gguf_iq3_xxs",
            QuantScheme::GgufIq1S => "gguf_iq1_s",
            QuantScheme::Mxfp4E2M1 => "mxfp4_e2m1",
            QuantScheme::Nvfp4E2M1 => "nvfp4_e2m1",
            QuantScheme::Mxfp6E2M3 => "mxfp6_e2m3",
            QuantScheme::Mxfp6E3M2 => "mxfp6_e3m2",
            QuantScheme::Mxfp8E4M3 => "mxfp8_e4m3",
            QuantScheme::Mxfp8E5M2 => "mxfp8_e5m2",
            QuantScheme::Nf4 => "nf4",
            QuantScheme::AwqInt4 => "awq_int4",
            QuantScheme::GptqInt4 => "gptq_int4",
            QuantScheme::BitNet158 => "bitnet158",
            QuantScheme::BnbFp4 => "bnb_fp4",
            QuantScheme::HqqInt4 => "hqq_int4",
            QuantScheme::HqqInt2 => "hqq_int2",
        }
    }
}

mod awq;
mod bitnet;
mod dot;
mod gptq;
mod nf4;

pub use awq::AwqInt4Codec;
pub use bitnet::BitNet158Codec;
pub use dot::QuantizedDotF32;
pub use gptq::GptqInt4Codec;
pub use nf4::Nf4DoubleQuantCodec;

// ============================================================================
// 8. QuantCodecError
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantCodecError {
    Spec(QuantSpecError),
    Gguf(GgufCodecError),
    Microscaling(MicroscalingError),
    SoftFloat(SoftFloatError),
    UnalignedElementCount {
        scheme: Option<QuantScheme>,
        block_elems: usize,
        actual: usize,
    },
    DataBufferLenMismatch {
        expected: usize,
        actual: usize,
    },
    ScaleBufferLenMismatch {
        expected: usize,
        actual: usize,
    },
    OutputBufferLenMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidGroupSize {
        scheme: QuantScheme,
        group_size: u32,
        align_required: u32,
    },
    InvalidGroupIndex {
        row: usize,
        group_idx: u32,
        num_groups: usize,
    },
    InvalidTernaryCode {
        byte_idx: usize,
        lane: u8,
    },
    ByteSizeOverflow {
        numel: u64,
    },
    EncodeUnsupported(QuantScheme),
    UnregisteredCustomQuant(u16),
}

impl From<QuantSpecError> for QuantCodecError {
    fn from(e: QuantSpecError) -> Self {
        Self::Spec(e)
    }
}

impl From<GgufCodecError> for QuantCodecError {
    fn from(e: GgufCodecError) -> Self {
        Self::Gguf(e)
    }
}

impl From<MicroscalingError> for QuantCodecError {
    fn from(e: MicroscalingError) -> Self {
        Self::Microscaling(e)
    }
}

impl From<SoftFloatError> for QuantCodecError {
    fn from(e: SoftFloatError) -> Self {
        Self::SoftFloat(e)
    }
}

impl fmt::Display for QuantCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Spec(e) => write!(f, "quant spec error: {e}"),
            Self::Gguf(e) => write!(f, "gguf codec error: {e}"),
            Self::Microscaling(e) => write!(f, "microscaling codec error: {e}"),
            Self::SoftFloat(e) => write!(f, "softfloat error: {e}"),
            Self::UnalignedElementCount {
                scheme,
                block_elems,
                actual,
            } => write!(
                f,
                "unaligned element count {actual} for {scheme:?} (block_elems={block_elems})"
            ),
            Self::DataBufferLenMismatch { expected, actual } => {
                write!(f, "data buffer length mismatch: expected {expected}, got {actual}")
            }
            Self::ScaleBufferLenMismatch { expected, actual } => {
                write!(f, "scale buffer length mismatch: expected {expected}, got {actual}")
            }
            Self::OutputBufferLenMismatch { expected, actual } => {
                write!(f, "output buffer length mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidGroupSize {
                scheme,
                group_size,
                align_required,
            } => write!(
                f,
                "invalid group_size {group_size} for {scheme:?} (requires multiple of {align_required})"
            ),
            Self::InvalidGroupIndex {
                row,
                group_idx,
                num_groups,
            } => write!(
                f,
                "GPTQ g_idx[{row}] = {group_idx} out of range (num_groups = {num_groups})"
            ),
            Self::InvalidTernaryCode { byte_idx, lane } => {
                write!(f, "reserved BitNet1.58 ternary code 0b11 at byte {byte_idx}, lane {lane}")
            }
            Self::ByteSizeOverflow { numel } => {
                write!(f, "quantized byte size overflow for {numel} elements")
            }
            Self::EncodeUnsupported(s) => write!(f, "encoding unsupported for {s:?}"),
            Self::UnregisteredCustomQuant(id) => {
                write!(f, "unregistered OOT CustomQuantId(0x{id:04X})")
            }
        }
    }
}

impl core::error::Error for QuantCodecError {}

// Gate 0 layout proofs.
const _: () = {
    assert!(core::mem::size_of::<Nf4DoubleQuantCodec>() == 8);
    assert!(core::mem::align_of::<Nf4DoubleQuantCodec>() == 4);
    assert!(core::mem::size_of::<AwqInt4Codec>() == 4);
    assert!(core::mem::align_of::<AwqInt4Codec>() == 4);
    assert!(core::mem::size_of::<GptqInt4Codec>() == 8);
    assert!(core::mem::align_of::<GptqInt4Codec>() == 4);
    assert!(core::mem::size_of::<BitNet158Codec>() == 8);
    assert!(core::mem::align_of::<BitNet158Codec>() == 4);
};
