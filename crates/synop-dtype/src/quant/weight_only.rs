//! Module `009`: `QuantCodecPair`, 17-arm `QuantBlockRegistry`, NF4/AWQ/GPTQ/BitNet1.58, and `QuantizedDotF32`.

use core::fmt;

use crate::format::StorageFormat;
use crate::fp8::{Fp8Codec, F8E4M3FN};
use crate::quant::extended_llm::{
    BnbFp4Codec, GgufIq1SCodec, GgufIq3XxsCodec, GgufIq4XsCodec, GgufQ2KCodec, GgufQ3KCodec,
    GgufQ4_1Codec, HqqInt2Codec, HqqInt4Codec,
};
use crate::quant::gguf::{
    GgufCodecError, GgufIq2XxsBlock, GgufIq4NlBlock, GgufQ4KBlock, GgufQ4_0Block, GgufQ5KBlock,
    GgufQ6KBlock, GgufQ8_0Block,
};
use crate::quant::microscaling::{
    MicroscalingBlockView, MicroscalingError, Mxfp4Codec, Mxfp6E2M3Codec, Mxfp6E3M2Codec,
    Mxfp8E4M3Codec, Mxfp8E5M2Codec, Nvfp4TwoLevelCodec,
};
use crate::quant::spec::{QuantBlockSpec, QuantScheme, QuantSpecError, ScaleStorageMode};
use crate::scalar::{ScalarCodec, F16};
use crate::softfloat::{Philox4x32, RoundingMode, SoftFloatError};

#[inline]
fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline]
fn round_f32_to_i32(x: f32, rnd: RoundingMode, salt: u64) -> i32 {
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

// ============================================================================
// 3. Nf4DoubleQuantCodec (8B repr(C), align 4, F8E4M3FN default + bnb 256-LUT)
// ============================================================================

/// Exact `bitsandbytes` `create_dynamic_map(signed=True, max_exponent_bits=7, total_bits=8)` 256-entry LUT.
const EXACT_BNB_DYNAMIC_FP8_LUT: [f32; 256] = [
    f32::from_bits(0xBF7E3333), f32::from_bits(0xBF7A999A), f32::from_bits(0xBF770000), f32::from_bits(0xBF736666),
    f32::from_bits(0xBF6FCCCD), f32::from_bits(0xBF6C3333), f32::from_bits(0xBF68999A), f32::from_bits(0xBF650000),
    f32::from_bits(0xBF616666), f32::from_bits(0xBF5DCCCD), f32::from_bits(0xBF5A3333), f32::from_bits(0xBF56999A),
    f32::from_bits(0xBF530000), f32::from_bits(0xBF4F6666), f32::from_bits(0xBF4BCCCD), f32::from_bits(0xBF483333),
    f32::from_bits(0xBF44999A), f32::from_bits(0xBF410000), f32::from_bits(0xBF3D6666), f32::from_bits(0xBF39CCCD),
    f32::from_bits(0xBF363333), f32::from_bits(0xBF32999A), f32::from_bits(0xBF2F0000), f32::from_bits(0xBF2B6666),
    f32::from_bits(0xBF27CCCD), f32::from_bits(0xBF243333), f32::from_bits(0xBF20999A), f32::from_bits(0xBF1D0000),
    f32::from_bits(0xBF196666), f32::from_bits(0xBF15CCCD), f32::from_bits(0xBF123333), f32::from_bits(0xBF0E999A),
    f32::from_bits(0xBF0B0000), f32::from_bits(0xBF076666), f32::from_bits(0xBF03CCCD), f32::from_bits(0xBF003333),
    f32::from_bits(0xBEF93334), f32::from_bits(0xBEF20000), f32::from_bits(0xBEEACCCC), f32::from_bits(0xBEE3999A),
    f32::from_bits(0xBEDC6666), f32::from_bits(0xBED53334), f32::from_bits(0xBECE0000), f32::from_bits(0xBEC6CCCC),
    f32::from_bits(0xBEBF999A), f32::from_bits(0xBEB86666), f32::from_bits(0xBEB13334), f32::from_bits(0xBEAA0000),
    f32::from_bits(0xBEA2CCCC), f32::from_bits(0xBE9B999A), f32::from_bits(0xBE946666), f32::from_bits(0xBE8D3334),
    f32::from_bits(0xBE860000), f32::from_bits(0xBE7D9999), f32::from_bits(0xBE6F3333), f32::from_bits(0xBE60CCCD),
    f32::from_bits(0xBE526666), f32::from_bits(0xBE440000), f32::from_bits(0xBE35999A), f32::from_bits(0xBE273333),
    f32::from_bits(0xBE18CCCD), f32::from_bits(0xBE0A6666), f32::from_bits(0xBDF80000), f32::from_bits(0xBDDB3334),
    f32::from_bits(0xBDC9EB85), f32::from_bits(0xBDC428F6), f32::from_bits(0xBDBE6666), f32::from_bits(0xBDB8A3D6),
    f32::from_bits(0xBDB2E148), f32::from_bits(0xBDAD1EB8), f32::from_bits(0xBDA75C2A), f32::from_bits(0xBDA1999A),
    f32::from_bits(0xBD9BD70A), f32::from_bits(0xBD96147B), f32::from_bits(0xBD9051EB), f32::from_bits(0xBD8A8F5D),
    f32::from_bits(0xBD84CCCD), f32::from_bits(0xBD7E147A), f32::from_bits(0xBD728F5D), f32::from_bits(0xBD670A3D),
    f32::from_bits(0xBD5B8520), f32::from_bits(0xBD500000), f32::from_bits(0xBD447AE2), f32::from_bits(0xBD38F5C2),
    f32::from_bits(0xBD2D70A4), f32::from_bits(0xBD21EB85), f32::from_bits(0xBD166666), f32::from_bits(0xBD0AE148),
    f32::from_bits(0xBCFEB852), f32::from_bits(0xBCE7AE15), f32::from_bits(0xBCD0A3D6), f32::from_bits(0xBCB9999A),
    f32::from_bits(0xBCA28F5D), f32::from_bits(0xBC8B851E), f32::from_bits(0xBC68F5C3), f32::from_bits(0xBC3AE148),
    f32::from_bits(0xBC1F3B64), f32::from_bits(0xBC160418), f32::from_bits(0xBC0CCCCD), f32::from_bits(0xBC039581),
    f32::from_bits(0xBBF4BC6A), f32::from_bits(0xBBE24DD3), f32::from_bits(0xBBCFDF3B), f32::from_bits(0xBBBD70A4),
    f32::from_bits(0xBBAB020D), f32::from_bits(0xBB989374), f32::from_bits(0xBB8624DD), f32::from_bits(0xBB676C8A),
    f32::from_bits(0xBB428F5C), f32::from_bits(0xBB1DB22D), f32::from_bits(0xBAF1A9FC), f32::from_bits(0xBAA7EF9D),
    f32::from_bits(0xBA7765FE), f32::from_bits(0xBA59E83D), f32::from_bits(0xBA3C6A7F), f32::from_bits(0xBA1EECC1),
    f32::from_bits(0xBA016F01), f32::from_bits(0xB9C7E282), f32::from_bits(0xB98CE704), f32::from_bits(0xB923D70A),
    f32::from_bits(0xB8BA1F4B), f32::from_bits(0xB88AEFB3), f32::from_bits(0xB8378034), f32::from_bits(0xB7B24207),
    f32::from_bits(0xB70205FF), f32::from_bits(0xB65A1A94), f32::from_bits(0xB513A3B7), f32::from_bits(0x00000000),
    f32::from_bits(0x3513A3B7), f32::from_bits(0x365A1A94), f32::from_bits(0x370205FF), f32::from_bits(0x37B24207),
    f32::from_bits(0x38378034), f32::from_bits(0x388AEFB3), f32::from_bits(0x38BA1F4B), f32::from_bits(0x3923D70A),
    f32::from_bits(0x398CE704), f32::from_bits(0x39C7E282), f32::from_bits(0x3A016F01), f32::from_bits(0x3A1EECC1),
    f32::from_bits(0x3A3C6A7F), f32::from_bits(0x3A59E83D), f32::from_bits(0x3A7765FE), f32::from_bits(0x3AA7EF9D),
    f32::from_bits(0x3AF1A9FC), f32::from_bits(0x3B1DB22D), f32::from_bits(0x3B428F5C), f32::from_bits(0x3B676C8A),
    f32::from_bits(0x3B8624DD), f32::from_bits(0x3B989374), f32::from_bits(0x3BAB020D), f32::from_bits(0x3BBD70A4),
    f32::from_bits(0x3BCFDF3B), f32::from_bits(0x3BE24DD3), f32::from_bits(0x3BF4BC6A), f32::from_bits(0x3C039581),
    f32::from_bits(0x3C0CCCCD), f32::from_bits(0x3C160418), f32::from_bits(0x3C1F3B64), f32::from_bits(0x3C3AE148),
    f32::from_bits(0x3C68F5C3), f32::from_bits(0x3C8B851E), f32::from_bits(0x3CA28F5D), f32::from_bits(0x3CB9999A),
    f32::from_bits(0x3CD0A3D6), f32::from_bits(0x3CE7AE15), f32::from_bits(0x3CFEB852), f32::from_bits(0x3D0AE148),
    f32::from_bits(0x3D166666), f32::from_bits(0x3D21EB85), f32::from_bits(0x3D2D70A4), f32::from_bits(0x3D38F5C2),
    f32::from_bits(0x3D447AE2), f32::from_bits(0x3D500000), f32::from_bits(0x3D5B8520), f32::from_bits(0x3D670A3D),
    f32::from_bits(0x3D728F5D), f32::from_bits(0x3D7E147A), f32::from_bits(0x3D84CCCD), f32::from_bits(0x3D8A8F5D),
    f32::from_bits(0x3D9051EB), f32::from_bits(0x3D96147B), f32::from_bits(0x3D9BD70A), f32::from_bits(0x3DA1999A),
    f32::from_bits(0x3DA75C2A), f32::from_bits(0x3DAD1EB8), f32::from_bits(0x3DB2E148), f32::from_bits(0x3DB8A3D6),
    f32::from_bits(0x3DBE6666), f32::from_bits(0x3DC428F6), f32::from_bits(0x3DC9EB85), f32::from_bits(0x3DDB3334),
    f32::from_bits(0x3DF80000), f32::from_bits(0x3E0A6666), f32::from_bits(0x3E18CCCD), f32::from_bits(0x3E273333),
    f32::from_bits(0x3E35999A), f32::from_bits(0x3E440000), f32::from_bits(0x3E526666), f32::from_bits(0x3E60CCCD),
    f32::from_bits(0x3E6F3333), f32::from_bits(0x3E7D9999), f32::from_bits(0x3E860000), f32::from_bits(0x3E8D3334),
    f32::from_bits(0x3E946666), f32::from_bits(0x3E9B999A), f32::from_bits(0x3EA2CCCC), f32::from_bits(0x3EAA0000),
    f32::from_bits(0x3EB13334), f32::from_bits(0x3EB86666), f32::from_bits(0x3EBF999A), f32::from_bits(0x3EC6CCCC),
    f32::from_bits(0x3ECE0000), f32::from_bits(0x3ED53334), f32::from_bits(0x3EDC6666), f32::from_bits(0x3EE3999A),
    f32::from_bits(0x3EEACCCC), f32::from_bits(0x3EF20000), f32::from_bits(0x3EF93334), f32::from_bits(0x3F003333),
    f32::from_bits(0x3F03CCCD), f32::from_bits(0x3F076666), f32::from_bits(0x3F0B0000), f32::from_bits(0x3F0E999A),
    f32::from_bits(0x3F123333), f32::from_bits(0x3F15CCCD), f32::from_bits(0x3F196666), f32::from_bits(0x3F1D0000),
    f32::from_bits(0x3F20999A), f32::from_bits(0x3F243333), f32::from_bits(0x3F27CCCD), f32::from_bits(0x3F2B6666),
    f32::from_bits(0x3F2F0000), f32::from_bits(0x3F32999A), f32::from_bits(0x3F363333), f32::from_bits(0x3F39CCCD),
    f32::from_bits(0x3F3D6666), f32::from_bits(0x3F410000), f32::from_bits(0x3F44999A), f32::from_bits(0x3F483333),
    f32::from_bits(0x3F4BCCCD), f32::from_bits(0x3F4F6666), f32::from_bits(0x3F530000), f32::from_bits(0x3F56999A),
    f32::from_bits(0x3F5A3333), f32::from_bits(0x3F5DCCCD), f32::from_bits(0x3F616666), f32::from_bits(0x3F650000),
    f32::from_bits(0x3F68999A), f32::from_bits(0x3F6C3333), f32::from_bits(0x3F6FCCCD), f32::from_bits(0x3F736666),
    f32::from_bits(0x3F770000), f32::from_bits(0x3F7A999A), f32::from_bits(0x3F7E3333), f32::from_bits(0x3F800000),
];

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Nf4DoubleQuantCodec {
    pub block_size: u32,
    pub dq_group_size: u16,
    pub msb_first_nibbles: bool,
    pub _pad: u8,
}

impl Nf4DoubleQuantCodec {
    pub const DEFAULT: Self = Self {
        block_size: 64,
        dq_group_size: 256,
        msb_first_nibbles: true,
        _pad: 0,
    };

    /// Exact QLoRA NF4 quantization levels in `[-1.0, +1.0]`.
    pub const NF4_LUT: [f32; 16] = [
        -1.0,
        -0.696_192_8,
        -0.525_073_05,
        -0.394_917_5,
        -0.284_441_38,
        -0.184_773_43,
        -0.091_050_04,
        0.0,
        0.079_580_3,
        0.160_930_2,
        0.246_112_3,
        0.337_915_24,
        0.440_709_83,
        0.562_617,
        0.722_956_84,
        1.0,
    ];

    /// Midpoints between consecutive `NF4_LUT` entries for O(4) binary decision.
    pub const NF4_MIDPOINTS: [f32; 15] = [
        -0.848_096_4,
        -0.610_632_9,
        -0.459_995_27,
        -0.339_679_45,
        -0.234_607_4,
        -0.137_911_73,
        -0.045_525_02,
        0.039_790_15,
        0.120_255_25,
        0.203_521_25,
        0.292_013_76,
        0.389_312_54,
        0.501_663_4,
        0.642_786_9,
        0.861_478_4,
    ];

    pub const BNB_DYNAMIC_FP8_LUT: [f32; 256] = EXACT_BNB_DYNAMIC_FP8_LUT;

    pub const fn new(
        blk: u32,
        dq_grp: u16,
        msb_first: bool,
    ) -> Result<Self, QuantCodecError> {
        if blk < 2 || blk % 2 != 0 {
            return Err(QuantCodecError::InvalidGroupSize {
                scheme: QuantScheme::Nf4,
                group_size: blk,
                align_required: 2,
            });
        }
        if dq_grp == 0 {
            return Err(QuantCodecError::InvalidGroupSize {
                scheme: QuantScheme::Nf4,
                group_size: dq_grp as u32,
                align_required: 1,
            });
        }
        Ok(Self {
            block_size: blk,
            dq_group_size: dq_grp,
            msb_first_nibbles: msb_first,
            _pad: 0,
        })
    }

    pub fn quantize_unit_f32(val: f32) -> u8 {
        let mut lo = 0usize;
        let mut hi = 15usize;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if val > Self::NF4_MIDPOINTS[mid] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo as u8
    }

    pub const fn dequantize_code(code: u8) -> f32 {
        Self::NF4_LUT[(code & 0x0F) as usize]
    }

    #[inline]
    fn pack_pair(&self, q0: u8, q1: u8) -> u8 {
        if self.msb_first_nibbles {
            ((q0 & 0x0F) << 4) | (q1 & 0x0F)
        } else {
            (q0 & 0x0F) | ((q1 & 0x0F) << 4)
        }
    }

    #[inline]
    fn unpack_pair(&self, byte: u8) -> (u8, u8) {
        if self.msb_first_nibbles {
            ((byte >> 4) & 0x0F, byte & 0x0F)
        } else {
            (byte & 0x0F, (byte >> 4) & 0x0F)
        }
    }

    pub fn encode_double_quant(
        &self,
        src: &[f32],
        pkt: &mut [u8],
        qa: &mut [F8E4M3FN],
        dqs: &mut [f32],
        off: &mut f32,
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let blk = self.block_size as usize;
        if src.len() % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::Nf4),
                block_elems: blk,
                actual: src.len(),
            });
        }
        let n_blocks = src.len() / blk;
        let req_pkt = src.len() / 2;
        let dq_grp = self.dq_group_size as usize;
        let n_dq = n_blocks.div_ceil(dq_grp);
        if pkt.len() != req_pkt {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_pkt,
                actual: pkt.len(),
            });
        }
        if qa.len() != n_blocks {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_blocks,
                actual: qa.len(),
            });
        }
        if dqs.len() != n_dq {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_dq,
                actual: dqs.len(),
            });
        }

        // Pass 1: compute mean offset over block absmaxes without heap allocation.
        let mut sum_absmax = 0.0f64;
        for b in 0..n_blocks {
            let chunk = &src[b * blk..(b + 1) * blk];
            let mut amax = 0.0f32;
            for &v in chunk {
                let av = f32_abs(v);
                if av > amax {
                    amax = av;
                }
            }
            sum_absmax += amax as f64;
        }
        let mean_off = if n_blocks > 0 {
            (sum_absmax / (n_blocks as f64)) as f32
        } else {
            0.0
        };
        *off = mean_off;

        // Pass 2: double-quantize per dq_group with F8E4M3FN secondary scales.
        for g in 0..n_dq {
            let b_start = g * dq_grp;
            let b_end = (b_start + dq_grp).min(n_blocks);
            let mut max_centered = 0.0f32;
            for b in b_start..b_end {
                let chunk = &src[b * blk..(b + 1) * blk];
                let mut amax = 0.0f32;
                for &v in chunk {
                    let av = f32_abs(v);
                    if av > amax {
                        amax = av;
                    }
                }
                let c = f32_abs(amax - mean_off);
                if c > max_centered {
                    max_centered = c;
                }
            }
            let s2 = if max_centered == 0.0 {
                1.0
            } else {
                max_centered / 448.0
            };
            dqs[g] = s2;
            let inv_s2 = 1.0 / s2;

            for b in b_start..b_end {
                let chunk = &src[b * blk..(b + 1) * blk];
                let mut amax = 0.0f32;
                for &v in chunk {
                    let av = f32_abs(v);
                    if av > amax {
                        amax = av;
                    }
                }
                let q_abs = F8E4M3FN::encode_f32((amax - mean_off) * inv_s2, rnd, b as u64);
                qa[b] = q_abs;
                let eff_absmax = q_abs.to_f32() * s2 + mean_off;
                let inv_a = if eff_absmax != 0.0 {
                    1.0 / eff_absmax
                } else {
                    0.0
                };
                for p in 0..(blk / 2) {
                    let c0 = Self::quantize_unit_f32(chunk[p * 2] * inv_a);
                    let c1 = Self::quantize_unit_f32(chunk[p * 2 + 1] * inv_a);
                    pkt[b * (blk / 2) + p] = self.pack_pair(c0, c1);
                }
            }
        }
        Ok(())
    }

    pub fn decode_double_quant(
        &self,
        pkt: &[u8],
        qa: &[F8E4M3FN],
        dqs: &[f32],
        off: f32,
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let blk = self.block_size as usize;
        if dst.len() % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::Nf4),
                block_elems: blk,
                actual: dst.len(),
            });
        }
        let n_blocks = dst.len() / blk;
        let dq_grp = self.dq_group_size as usize;
        let n_dq = n_blocks.div_ceil(dq_grp);
        if pkt.len() != dst.len() / 2 {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: dst.len() / 2,
                actual: pkt.len(),
            });
        }
        if qa.len() != n_blocks || dqs.len() != n_dq {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_blocks,
                actual: qa.len(),
            });
        }
        for b in 0..n_blocks {
            let s2 = dqs[b / dq_grp];
            let absmax = qa[b].to_f32() * s2 + off;
            for p in 0..(blk / 2) {
                let (c0, c1) = self.unpack_pair(pkt[b * (blk / 2) + p]);
                dst[b * blk + p * 2] = Self::dequantize_code(c0) * absmax;
                dst[b * blk + p * 2 + 1] = Self::dequantize_code(c1) * absmax;
            }
        }
        Ok(())
    }

    pub fn encode_double_quant_bnb_lut(
        &self,
        src: &[f32],
        pkt: &mut [u8],
        qa: &mut [u8],
        dqs: &mut [f32],
        off: &mut f32,
        _rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let blk = self.block_size as usize;
        if src.len() % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::Nf4),
                block_elems: blk,
                actual: src.len(),
            });
        }
        let n_blocks = src.len() / blk;
        let dq_grp = self.dq_group_size as usize;
        let n_dq = n_blocks.div_ceil(dq_grp);
        if pkt.len() != src.len() / 2 {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: src.len() / 2,
                actual: pkt.len(),
            });
        }
        if qa.len() != n_blocks || dqs.len() != n_dq {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_blocks,
                actual: qa.len(),
            });
        }
        let mut sum_absmax = 0.0f64;
        for b in 0..n_blocks {
            let mut amax = 0.0f32;
            for &v in &src[b * blk..(b + 1) * blk] {
                let av = f32_abs(v);
                if av > amax {
                    amax = av;
                }
            }
            sum_absmax += amax as f64;
        }
        let mean_off = if n_blocks > 0 {
            (sum_absmax / (n_blocks as f64)) as f32
        } else {
            0.0
        };
        *off = mean_off;

        for g in 0..n_dq {
            let b_start = g * dq_grp;
            let b_end = (b_start + dq_grp).min(n_blocks);
            let mut max_c = 0.0f32;
            for b in b_start..b_end {
                let mut amax = 0.0f32;
                for &v in &src[b * blk..(b + 1) * blk] {
                    let av = f32_abs(v);
                    if av > amax {
                        amax = av;
                    }
                }
                let c = f32_abs(amax - mean_off);
                if c > max_c {
                    max_c = c;
                }
            }
            let s2 = if max_c == 0.0 { 1.0 } else { max_c };
            dqs[g] = s2;
            let inv_s2 = 1.0 / s2;

            for b in b_start..b_end {
                let chunk = &src[b * blk..(b + 1) * blk];
                let mut amax = 0.0f32;
                for &v in chunk {
                    let av = f32_abs(v);
                    if av > amax {
                        amax = av;
                    }
                }
                let unit = ((amax - mean_off) * inv_s2).clamp(-1.0, 1.0);
                // O(log2 256) = 8-step binary search over sorted BNB_DYNAMIC_FP8_LUT.
                let mut lo = 0usize;
                let mut hi = 255usize;
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    if Self::BNB_DYNAMIC_FP8_LUT[mid] < unit {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let best_idx = if lo > 0
                    && f32_abs(unit - Self::BNB_DYNAMIC_FP8_LUT[lo - 1])
                        < f32_abs(unit - Self::BNB_DYNAMIC_FP8_LUT[lo])
                {
                    (lo - 1) as u8
                } else {
                    lo as u8
                };
                qa[b] = best_idx;
                let eff_absmax = Self::BNB_DYNAMIC_FP8_LUT[best_idx as usize] * s2 + mean_off;
                let inv_a = if eff_absmax != 0.0 {
                    1.0 / eff_absmax
                } else {
                    0.0
                };
                for p in 0..(blk / 2) {
                    let c0 = Self::quantize_unit_f32(chunk[p * 2] * inv_a);
                    let c1 = Self::quantize_unit_f32(chunk[p * 2 + 1] * inv_a);
                    pkt[b * (blk / 2) + p] = self.pack_pair(c0, c1);
                }
            }
        }
        Ok(())
    }

    pub fn decode_double_quant_bnb_lut(
        &self,
        pkt: &[u8],
        qa: &[u8],
        dqs: &[f32],
        off: f32,
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let blk = self.block_size as usize;
        if dst.len() % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::Nf4),
                block_elems: blk,
                actual: dst.len(),
            });
        }
        let n_blocks = dst.len() / blk;
        let dq_grp = self.dq_group_size as usize;
        let n_dq = n_blocks.div_ceil(dq_grp);
        if pkt.len() != dst.len() / 2 {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: dst.len() / 2,
                actual: pkt.len(),
            });
        }
        if qa.len() != n_blocks || dqs.len() != n_dq {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_blocks,
                actual: qa.len(),
            });
        }
        for b in 0..n_blocks {
            let s2 = dqs[b / dq_grp];
            let absmax = Self::BNB_DYNAMIC_FP8_LUT[qa[b] as usize] * s2 + off;
            for p in 0..(blk / 2) {
                let (c0, c1) = self.unpack_pair(pkt[b * (blk / 2) + p]);
                dst[b * blk + p * 2] = Self::dequantize_code(c0) * absmax;
                dst[b * blk + p * 2 + 1] = Self::dequantize_code(c1) * absmax;
            }
        }
        Ok(())
    }
}

impl QuantCodecPair for Nf4DoubleQuantCodec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(QuantScheme::Nf4)
    }
    fn block_elements(&self) -> usize {
        self.block_size as usize
    }
    fn block_bytes(&self) -> usize {
        (self.block_size as usize) / 2
    }
    fn scale_storage_mode(&self) -> ScaleStorageMode {
        ScaleStorageMode::SplitTwoLevel
    }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        let blk = self.block_size as usize;
        if numel % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::Nf4),
                block_elems: blk,
                actual: numel,
            });
        }
        Ok(numel / 2)
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        let blk = self.block_size as usize;
        if numel % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::Nf4),
                block_elems: blk,
                actual: numel,
            });
        }
        Ok(numel / blk)
    }
    fn encode_from_f32(
        &self,
        src: &[f32],
        dst: &mut [u8],
        s_out: &mut [f32],
        _rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(src.len())?;
        let req_s = self.required_scale_f32s(src.len())?;
        if dst.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: dst.len(),
            });
        }
        if s_out.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: s_out.len(),
            });
        }
        let blk = self.block_size as usize;
        for b in 0..req_s {
            let chunk = &src[b * blk..(b + 1) * blk];
            let mut amax = 0.0f32;
            for &v in chunk {
                let av = f32_abs(v);
                if av > amax {
                    amax = av;
                }
            }
            s_out[b] = amax;
            let inv_a = if amax != 0.0 { 1.0 / amax } else { 0.0 };
            for p in 0..(blk / 2) {
                let c0 = Self::quantize_unit_f32(chunk[p * 2] * inv_a);
                let c1 = Self::quantize_unit_f32(chunk[p * 2 + 1] * inv_a);
                dst[b * (blk / 2) + p] = self.pack_pair(c0, c1);
            }
        }
        Ok(())
    }
    fn decode_to_f32(
        &self,
        src: &[u8],
        scale: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(dst.len())?;
        let req_s = self.required_scale_f32s(dst.len())?;
        if src.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: src.len(),
            });
        }
        if scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: scale.len(),
            });
        }
        let blk = self.block_size as usize;
        for b in 0..req_s {
            let amax = scale[b];
            for p in 0..(blk / 2) {
                let (c0, c1) = self.unpack_pair(src[b * (blk / 2) + p]);
                dst[b * blk + p * 2] = Self::dequantize_code(c0) * amax;
                dst[b * blk + p * 2 + 1] = Self::dequantize_code(c1) * amax;
            }
        }
        Ok(())
    }
    fn dot_f32(
        &self,
        q_lhs: &[u8],
        lhs_scale: &[f32],
        rhs_f32: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let req_d = self.required_dst_bytes(rhs_f32.len())?;
        let req_s = self.required_scale_f32s(rhs_f32.len())?;
        if q_lhs.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: q_lhs.len(),
            });
        }
        if lhs_scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: lhs_scale.len(),
            });
        }
        let blk = self.block_size as usize;
        let mut acc = 0.0f32;
        for b in 0..req_s {
            let amax = lhs_scale[b];
            let mut b_acc = 0.0f32;
            for p in 0..(blk / 2) {
                let (c0, c1) = self.unpack_pair(q_lhs[b * (blk / 2) + p]);
                b_acc += Self::dequantize_code(c0) * rhs_f32[b * blk + p * 2];
                b_acc += Self::dequantize_code(c1) * rhs_f32[b * blk + p * 2 + 1];
            }
            acc += b_acc * amax;
        }
        Ok(acc)
    }
}

// ============================================================================
// 4. AwqInt4Codec (4B repr(C), align 4, asymmetric PACK/UNPACK_ORDER)
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AwqInt4Codec {
    pub group_size: u32,
}

impl AwqInt4Codec {
    pub const DEFAULT: Self = Self { group_size: 128 };
    pub const ELEMS_PER_WORD: usize = 8;
    pub const PACK_ORDER: [u8; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    pub const UNPACK_ORDER: [u8; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

    pub const fn new(group_size: u32) -> Result<Self, QuantCodecError> {
        if group_size < 8 || group_size % 8 != 0 {
            return Err(QuantCodecError::InvalidGroupSize {
                scheme: QuantScheme::AwqInt4,
                group_size,
                align_required: 8,
            });
        }
        Ok(Self { group_size })
    }

    pub const fn pack_word(nibbles: [u8; 8]) -> u32 {
        let mut word = 0u32;
        let mut i = 0usize;
        while i < 8 {
            let dst_slot = Self::PACK_ORDER[i] as u32;
            word |= ((nibbles[i] & 0x0F) as u32) << (dst_slot * 4);
            i += 1;
        }
        word
    }

    pub const fn unpack_word(word: u32) -> [u8; 8] {
        let mut out = [0u8; 8];
        let mut slot = 0usize;
        while slot < 8 {
            let nib = ((word >> (slot * 4)) & 0x0F) as u8;
            out[Self::UNPACK_ORDER[slot] as usize] = nib;
            slot += 1;
        }
        out
    }

    pub fn encode_grouped(
        &self,
        src: &[f32],
        qw: &mut [u8],
        s: &mut [F16],
        z: &mut [u8],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let grp = self.group_size as usize;
        if src.len() % grp != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::AwqInt4),
                block_elems: grp,
                actual: src.len(),
            });
        }
        let n_groups = src.len() / grp;
        let req_qw = src.len() / 2;
        if qw.len() != req_qw {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_qw,
                actual: qw.len(),
            });
        }
        if s.len() != n_groups || z.len() != n_groups {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_groups,
                actual: s.len().min(z.len()),
            });
        }
        for g in 0..n_groups {
            let chunk = &src[g * grp..(g + 1) * grp];
            let mut mn = chunk[0];
            let mut mx = chunk[0];
            for &v in &chunk[1..] {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let scale_f32 = (mx - mn) / 15.0;
            let scale_h = F16::from_f32_rounded(scale_f32, RoundingMode::NearestEven, 0);
            let eff_s = scale_h.to_f32();
            let zero = if eff_s != 0.0 {
                round_f32_to_i32(-mn / eff_s, rnd, g as u64).clamp(0, 15) as u8
            } else {
                0
            };
            s[g] = scale_h;
            z[g] = zero;
            let inv_s = if eff_s != 0.0 { 1.0 / eff_s } else { 0.0 };
            for w in 0..(grp / 8) {
                let mut nibs = [0u8; 8];
                for k in 0..8 {
                    let i = w * 8 + k;
                    let q = (round_f32_to_i32(chunk[i] * inv_s, rnd, (g * grp + i) as u64)
                        + zero as i32)
                        .clamp(0, 15) as u8;
                    nibs[k] = q;
                }
                let word = Self::pack_word(nibs);
                let byte_off = (g * (grp / 8) + w) * 4;
                qw[byte_off..byte_off + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        Ok(())
    }

    pub fn decode_grouped(
        &self,
        qw: &[u8],
        s: &[F16],
        z: &[u8],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let grp = self.group_size as usize;
        if dst.len() % grp != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::AwqInt4),
                block_elems: grp,
                actual: dst.len(),
            });
        }
        let n_groups = dst.len() / grp;
        if qw.len() != dst.len() / 2 {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: dst.len() / 2,
                actual: qw.len(),
            });
        }
        if s.len() != n_groups || z.len() != n_groups {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_groups,
                actual: s.len().min(z.len()),
            });
        }
        for g in 0..n_groups {
            let eff_s = s[g].to_f32();
            let zp = (z[g] & 0x0F) as i32;
            for w in 0..(grp / 8) {
                let byte_off = (g * (grp / 8) + w) * 4;
                let word = u32::from_le_bytes([
                    qw[byte_off],
                    qw[byte_off + 1],
                    qw[byte_off + 2],
                    qw[byte_off + 3],
                ]);
                let nibs = Self::unpack_word(word);
                for k in 0..8 {
                    dst[g * grp + w * 8 + k] = ((nibs[k] as i32) - zp) as f32 * eff_s;
                }
            }
        }
        Ok(())
    }

    pub fn pack_qzeros_words(z: &[u8], qz_le: &mut [u8]) -> Result<(), QuantCodecError> {
        if z.len() % 8 != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::AwqInt4),
                block_elems: 8,
                actual: z.len(),
            });
        }
        let req = z.len() / 2;
        if qz_le.len() != req {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req,
                actual: qz_le.len(),
            });
        }
        for w in 0..(z.len() / 8) {
            let nibs: [u8; 8] = z[w * 8..(w + 1) * 8].try_into().expect("8");
            let word = Self::pack_word(nibs);
            qz_le[w * 4..w * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }

    pub fn unpack_qzeros_words(qz_le: &[u8], z: &mut [u8]) -> Result<(), QuantCodecError> {
        if z.len() % 8 != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::AwqInt4),
                block_elems: 8,
                actual: z.len(),
            });
        }
        let req = z.len() / 2;
        if qz_le.len() != req {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req,
                actual: qz_le.len(),
            });
        }
        for w in 0..(z.len() / 8) {
            let word = u32::from_le_bytes([
                qz_le[w * 4],
                qz_le[w * 4 + 1],
                qz_le[w * 4 + 2],
                qz_le[w * 4 + 3],
            ]);
            let nibs = Self::unpack_word(word);
            z[w * 8..(w + 1) * 8].copy_from_slice(&nibs);
        }
        Ok(())
    }
}

impl QuantCodecPair for AwqInt4Codec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(QuantScheme::AwqInt4)
    }
    fn block_elements(&self) -> usize {
        self.group_size as usize
    }
    fn block_bytes(&self) -> usize {
        (self.group_size as usize) / 2
    }
    fn scale_storage_mode(&self) -> ScaleStorageMode {
        ScaleStorageMode::SplitScaleBuffer
    }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        let grp = self.group_size as usize;
        if numel % grp != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::AwqInt4),
                block_elems: grp,
                actual: numel,
            });
        }
        Ok(numel / 2)
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        let grp = self.group_size as usize;
        if numel % grp != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::AwqInt4),
                block_elems: grp,
                actual: numel,
            });
        }
        // Interleaved `[scale_0, zero_0, scale_1, zero_1, ...]`.
        Ok((numel / grp) * 2)
    }
    fn encode_from_f32(
        &self,
        src: &[f32],
        dst: &mut [u8],
        s_out: &mut [f32],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(src.len())?;
        let req_s = self.required_scale_f32s(src.len())?;
        if dst.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: dst.len(),
            });
        }
        if s_out.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: s_out.len(),
            });
        }
        let grp = self.group_size as usize;
        let n_groups = src.len() / grp;
        for g in 0..n_groups {
            let chunk = &src[g * grp..(g + 1) * grp];
            let mut mn = chunk[0];
            let mut mx = chunk[0];
            for &v in &chunk[1..] {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let scale_h = F16::from_f32_rounded((mx - mn) / 15.0, RoundingMode::NearestEven, 0);
            let eff_s = scale_h.to_f32();
            let zero = if eff_s != 0.0 {
                round_f32_to_i32(-mn / eff_s, rnd, g as u64).clamp(0, 15) as u8
            } else {
                0
            };
            s_out[g * 2] = eff_s;
            s_out[g * 2 + 1] = zero as f32;
            let inv_s = if eff_s != 0.0 { 1.0 / eff_s } else { 0.0 };
            for w in 0..(grp / 8) {
                let mut nibs = [0u8; 8];
                for k in 0..8 {
                    let i = w * 8 + k;
                    nibs[k] = (round_f32_to_i32(chunk[i] * inv_s, rnd, (g * grp + i) as u64)
                        + zero as i32)
                        .clamp(0, 15) as u8;
                }
                let word = Self::pack_word(nibs);
                let byte_off = (g * (grp / 8) + w) * 4;
                dst[byte_off..byte_off + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        Ok(())
    }
    fn decode_to_f32(
        &self,
        src: &[u8],
        scale: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(dst.len())?;
        let req_s = self.required_scale_f32s(dst.len())?;
        if src.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: src.len(),
            });
        }
        if scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: scale.len(),
            });
        }
        let grp = self.group_size as usize;
        let n_groups = dst.len() / grp;
        for g in 0..n_groups {
            let eff_s = scale[g * 2];
            let zp = (scale[g * 2 + 1] as i32).clamp(0, 15);
            for w in 0..(grp / 8) {
                let byte_off = (g * (grp / 8) + w) * 4;
                let word = u32::from_le_bytes([
                    src[byte_off],
                    src[byte_off + 1],
                    src[byte_off + 2],
                    src[byte_off + 3],
                ]);
                let nibs = Self::unpack_word(word);
                for k in 0..8 {
                    dst[g * grp + w * 8 + k] = ((nibs[k] as i32) - zp) as f32 * eff_s;
                }
            }
        }
        Ok(())
    }
    fn dot_f32(
        &self,
        q_lhs: &[u8],
        lhs_scale: &[f32],
        rhs_f32: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let req_d = self.required_dst_bytes(rhs_f32.len())?;
        let req_s = self.required_scale_f32s(rhs_f32.len())?;
        if q_lhs.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: q_lhs.len(),
            });
        }
        if lhs_scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: lhs_scale.len(),
            });
        }
        let grp = self.group_size as usize;
        let n_groups = rhs_f32.len() / grp;
        let mut acc = 0.0f32;
        for g in 0..n_groups {
            let eff_s = lhs_scale[g * 2];
            let zp = (lhs_scale[g * 2 + 1] as i32).clamp(0, 15);
            let mut g_acc = 0.0f32;
            for w in 0..(grp / 8) {
                let byte_off = (g * (grp / 8) + w) * 4;
                let word = u32::from_le_bytes([
                    q_lhs[byte_off],
                    q_lhs[byte_off + 1],
                    q_lhs[byte_off + 2],
                    q_lhs[byte_off + 3],
                ]);
                let nibs = Self::unpack_word(word);
                for k in 0..8 {
                    g_acc += ((nibs[k] as i32) - zp) as f32 * rhs_f32[g * grp + w * 8 + k];
                }
            }
            acc += g_acc * eff_s;
        }
        Ok(acc)
    }
}

// ============================================================================
// 5. GptqInt4Codec (8B repr(C), align 4, v1 z-1 vs v2 z, orthogonal K/N axes)
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GptqInt4Codec {
    pub group_size: u32,
    pub qzeros_v1_plus_one: bool,
    pub _pad: [u8; 3],
}

impl GptqInt4Codec {
    pub const DEFAULT_V2: Self = Self {
        group_size: 128,
        qzeros_v1_plus_one: false,
        _pad: [0; 3],
    };
    pub const DEFAULT_V1: Self = Self {
        group_size: 128,
        qzeros_v1_plus_one: true,
        _pad: [0; 3],
    };
    pub const ELEMS_PER_WORD: usize = 8;

    pub const fn new(group_size: u32, v1_plus_one: bool) -> Result<Self, QuantCodecError> {
        if group_size < 8 || group_size % 8 != 0 {
            return Err(QuantCodecError::InvalidGroupSize {
                scheme: QuantScheme::GptqInt4,
                group_size,
                align_required: 8,
            });
        }
        Ok(Self {
            group_size,
            qzeros_v1_plus_one: v1_plus_one,
            _pad: [0; 3],
        })
    }

    pub const fn pack_word_seq(nibbles: [u8; 8]) -> u32 {
        let mut word = 0u32;
        let mut i = 0usize;
        while i < 8 {
            word |= ((nibbles[i] & 0x0F) as u32) << (i * 4);
            i += 1;
        }
        word
    }

    pub const fn unpack_word_seq(word: u32) -> [u8; 8] {
        let mut out = [0u8; 8];
        let mut i = 0usize;
        while i < 8 {
            out[i] = ((word >> (i * 4)) & 0x0F) as u8;
            i += 1;
        }
        out
    }

    pub const fn decode_zero_nibble(&self, stored: u8) -> u8 {
        let nib = stored & 0x0F;
        if self.qzeros_v1_plus_one {
            nib.wrapping_add(1) & 0x0F
        } else {
            nib
        }
    }

    pub const fn encode_zero_nibble(&self, zero: u8) -> u8 {
        let z = zero & 0x0F;
        if self.qzeros_v1_plus_one {
            z.wrapping_sub(1) & 0x0F
        } else {
            z
        }
    }

    /// Decodes a GPTQ matrix `[in_f, out_f]` where `qw` packs 8 rows along `K` (`in_f`)
    /// and `qz` packs 8 columns along `N` (`out_f`), with optional `g_idx` (act-order).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_matrix_with_g_idx(
        &self,
        qw: &[u8],
        s: &[F16],
        qz: &[u8],
        g_idx: Option<&[u32]>,
        in_f: usize,
        out_f: usize,
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let grp = self.group_size as usize;
        if in_f % 8 != 0 || in_f % grp != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::GptqInt4),
                block_elems: grp,
                actual: in_f,
            });
        }
        if out_f % 8 != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::GptqInt4),
                block_elems: 8,
                actual: out_f,
            });
        }
        let num_groups = in_f / grp;
        let req_qw = (in_f / 8) * out_f * 4;
        let req_qz = num_groups * (out_f / 8) * 4;
        let req_s = num_groups * out_f;
        if qw.len() != req_qw {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_qw,
                actual: qw.len(),
            });
        }
        if s.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: s.len(),
            });
        }
        if qz.len() != req_qz {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_qz,
                actual: qz.len(),
            });
        }
        if dst.len() != in_f * out_f {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: in_f * out_f,
                actual: dst.len(),
            });
        }
        if let Some(gi) = g_idx {
            if gi.len() != in_f {
                return Err(QuantCodecError::OutputBufferLenMismatch {
                    expected: in_f,
                    actual: gi.len(),
                });
            }
        }

        for k_word in 0..(in_f / 8) {
            for col in 0..out_f {
                let qw_off = (k_word * out_f + col) * 4;
                let word = u32::from_le_bytes([
                    qw[qw_off],
                    qw[qw_off + 1],
                    qw[qw_off + 2],
                    qw[qw_off + 3],
                ]);
                let nibs = Self::unpack_word_seq(word);
                for bit_row in 0..8 {
                    let row = k_word * 8 + bit_row;
                    let g = match g_idx {
                        Some(gi) => {
                            let idx = gi[row] as usize;
                            if idx >= num_groups {
                                return Err(QuantCodecError::InvalidGroupIndex {
                                    row,
                                    group_idx: gi[row],
                                    num_groups,
                                });
                            }
                            idx
                        }
                        None => row / grp,
                    };
                    let scale = s[g * out_f + col].to_f32();
                    let qz_off = (g * (out_f / 8) + (col / 8)) * 4;
                    let z_word = u32::from_le_bytes([
                        qz[qz_off],
                        qz[qz_off + 1],
                        qz[qz_off + 2],
                        qz[qz_off + 3],
                    ]);
                    let stored_z = ((z_word >> ((col % 8) * 4)) & 0x0F) as u8;
                    let zp = self.decode_zero_nibble(stored_z) as i32;
                    dst[row * out_f + col] = ((nibs[bit_row] as i32) - zp) as f32 * scale;
                }
            }
        }
        Ok(())
    }

    pub fn encode_grouped_1d(
        &self,
        src: &[f32],
        qw: &mut [u8],
        s: &mut [F16],
        z: &mut [u8],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let grp = self.group_size as usize;
        if src.len() % grp != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::GptqInt4),
                block_elems: grp,
                actual: src.len(),
            });
        }
        let n_groups = src.len() / grp;
        if qw.len() != src.len() / 2 {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: src.len() / 2,
                actual: qw.len(),
            });
        }
        if s.len() != n_groups || z.len() != n_groups {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_groups,
                actual: s.len().min(z.len()),
            });
        }
        for g in 0..n_groups {
            let chunk = &src[g * grp..(g + 1) * grp];
            let mut mn = chunk[0];
            let mut mx = chunk[0];
            for &v in &chunk[1..] {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let scale_h = F16::from_f32_rounded((mx - mn) / 15.0, RoundingMode::NearestEven, 0);
            let eff_s = scale_h.to_f32();
            let zero = if eff_s != 0.0 {
                round_f32_to_i32(-mn / eff_s, rnd, g as u64).clamp(0, 15) as u8
            } else {
                0
            };
            s[g] = scale_h;
            z[g] = self.encode_zero_nibble(zero);
            let inv_s = if eff_s != 0.0 { 1.0 / eff_s } else { 0.0 };
            for w in 0..(grp / 8) {
                let mut nibs = [0u8; 8];
                for k in 0..8 {
                    let i = w * 8 + k;
                    nibs[k] = (round_f32_to_i32(chunk[i] * inv_s, rnd, (g * grp + i) as u64)
                        + zero as i32)
                        .clamp(0, 15) as u8;
                }
                let word = Self::pack_word_seq(nibs);
                let byte_off = (g * (grp / 8) + w) * 4;
                qw[byte_off..byte_off + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        Ok(())
    }
}

impl QuantCodecPair for GptqInt4Codec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(QuantScheme::GptqInt4)
    }
    fn block_elements(&self) -> usize {
        self.group_size as usize
    }
    fn block_bytes(&self) -> usize {
        (self.group_size as usize) / 2
    }
    fn scale_storage_mode(&self) -> ScaleStorageMode {
        ScaleStorageMode::SplitScaleBuffer
    }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        let grp = self.group_size as usize;
        if numel % grp != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::GptqInt4),
                block_elems: grp,
                actual: numel,
            });
        }
        Ok(numel / 2)
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        let grp = self.group_size as usize;
        if numel % grp != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::GptqInt4),
                block_elems: grp,
                actual: numel,
            });
        }
        Ok((numel / grp) * 2)
    }
    fn encode_from_f32(
        &self,
        src: &[f32],
        dst: &mut [u8],
        s_out: &mut [f32],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(src.len())?;
        let req_s = self.required_scale_f32s(src.len())?;
        if dst.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: dst.len(),
            });
        }
        if s_out.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: s_out.len(),
            });
        }
        let grp = self.group_size as usize;
        let n_groups = src.len() / grp;
        for g in 0..n_groups {
            let chunk = &src[g * grp..(g + 1) * grp];
            let mut mn = chunk[0];
            let mut mx = chunk[0];
            for &v in &chunk[1..] {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let scale_h = F16::from_f32_rounded((mx - mn) / 15.0, RoundingMode::NearestEven, 0);
            let eff_s = scale_h.to_f32();
            let zero = if eff_s != 0.0 {
                round_f32_to_i32(-mn / eff_s, rnd, g as u64).clamp(0, 15) as u8
            } else {
                0
            };
            s_out[g * 2] = eff_s;
            s_out[g * 2 + 1] = self.encode_zero_nibble(zero) as f32;
            let inv_s = if eff_s != 0.0 { 1.0 / eff_s } else { 0.0 };
            for w in 0..(grp / 8) {
                let mut nibs = [0u8; 8];
                for k in 0..8 {
                    let i = w * 8 + k;
                    nibs[k] = (round_f32_to_i32(chunk[i] * inv_s, rnd, (g * grp + i) as u64)
                        + zero as i32)
                        .clamp(0, 15) as u8;
                }
                let word = Self::pack_word_seq(nibs);
                let byte_off = (g * (grp / 8) + w) * 4;
                dst[byte_off..byte_off + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        Ok(())
    }
    fn decode_to_f32(
        &self,
        src: &[u8],
        scale: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(dst.len())?;
        let req_s = self.required_scale_f32s(dst.len())?;
        if src.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: src.len(),
            });
        }
        if scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: scale.len(),
            });
        }
        let grp = self.group_size as usize;
        let n_groups = dst.len() / grp;
        for g in 0..n_groups {
            let eff_s = scale[g * 2];
            let zp = self.decode_zero_nibble(scale[g * 2 + 1] as u8) as i32;
            for w in 0..(grp / 8) {
                let byte_off = (g * (grp / 8) + w) * 4;
                let word = u32::from_le_bytes([
                    src[byte_off],
                    src[byte_off + 1],
                    src[byte_off + 2],
                    src[byte_off + 3],
                ]);
                let nibs = Self::unpack_word_seq(word);
                for k in 0..8 {
                    dst[g * grp + w * 8 + k] = ((nibs[k] as i32) - zp) as f32 * eff_s;
                }
            }
        }
        Ok(())
    }
    fn dot_f32(
        &self,
        q_lhs: &[u8],
        lhs_scale: &[f32],
        rhs_f32: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let req_d = self.required_dst_bytes(rhs_f32.len())?;
        let req_s = self.required_scale_f32s(rhs_f32.len())?;
        if q_lhs.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: q_lhs.len(),
            });
        }
        if lhs_scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: lhs_scale.len(),
            });
        }
        let grp = self.group_size as usize;
        let n_groups = rhs_f32.len() / grp;
        let mut acc = 0.0f32;
        for g in 0..n_groups {
            let eff_s = lhs_scale[g * 2];
            let zp = self.decode_zero_nibble(lhs_scale[g * 2 + 1] as u8) as i32;
            let mut g_acc = 0.0f32;
            for w in 0..(grp / 8) {
                let byte_off = (g * (grp / 8) + w) * 4;
                let word = u32::from_le_bytes([
                    q_lhs[byte_off],
                    q_lhs[byte_off + 1],
                    q_lhs[byte_off + 2],
                    q_lhs[byte_off + 3],
                ]);
                let nibs = Self::unpack_word_seq(word);
                for k in 0..8 {
                    g_acc += ((nibs[k] as i32) - zp) as f32 * rhs_f32[g * grp + w * 8 + k];
                }
            }
            acc += g_acc * eff_s;
        }
        Ok(acc)
    }
}

// ============================================================================
// 6. BitNet158Codec (8B repr(C), align 4, 2b/trit, 0x55 = all-zero, rejects 0b11)
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BitNet158Codec {
    pub block_size: u32,
    pub interleaved_i2s: bool,
    pub _pad: [u8; 3],
}

impl BitNet158Codec {
    pub const DEFAULT_I2S: Self = Self {
        block_size: 128,
        interleaved_i2s: true,
        _pad: [0; 3],
    };
    pub const CONTIGUOUS_4B: Self = Self {
        block_size: 128,
        interleaved_i2s: false,
        _pad: [0; 3],
    };
    pub const ALL_ZERO_BYTE: u8 = 0x55;
    pub const CODE_NEG_ONE: u8 = 0b00;
    pub const CODE_ZERO: u8 = 0b01;
    pub const CODE_POS_ONE: u8 = 0b10;
    pub const CODE_RESERVED: u8 = 0b11;
    pub const ABSMEAN_EPS: f32 = 1e-5;

    pub const fn new(block_size: u32, interleaved_i2s: bool) -> Result<Self, QuantCodecError> {
        let align = if interleaved_i2s { 128 } else { 4 };
        if block_size < align || block_size % align != 0 {
            return Err(QuantCodecError::InvalidGroupSize {
                scheme: QuantScheme::BitNet158,
                group_size: block_size,
                align_required: align,
            });
        }
        Ok(Self {
            block_size,
            interleaved_i2s,
            _pad: [0; 3],
        })
    }

    pub const fn encode_trit(trit: i8) -> Result<u8, QuantCodecError> {
        match trit {
            -1 => Ok(Self::CODE_NEG_ONE),
            0 => Ok(Self::CODE_ZERO),
            1 => Ok(Self::CODE_POS_ONE),
            _ => Err(QuantCodecError::InvalidTernaryCode {
                byte_idx: 0,
                lane: 0,
            }),
        }
    }

    pub const fn decode_trit(code: u8) -> Result<i8, QuantCodecError> {
        match code & 0x03 {
            Self::CODE_NEG_ONE => Ok(-1),
            Self::CODE_ZERO => Ok(0),
            Self::CODE_POS_ONE => Ok(1),
            _ => Err(QuantCodecError::InvalidTernaryCode {
                byte_idx: 0,
                lane: 0,
            }),
        }
    }

    pub fn compute_absmean_scale(src: &[f32]) -> f32 {
        if src.is_empty() {
            return Self::ABSMEAN_EPS;
        }
        let mut sum = 0.0f64;
        for &v in src {
            sum += f32_abs(v) as f64;
        }
        let mean = (sum / (src.len() as f64)) as f32;
        if mean < Self::ABSMEAN_EPS {
            Self::ABSMEAN_EPS
        } else {
            mean
        }
    }

    #[inline]
    fn elem_byte_lane(&self, blk: usize, pos: usize) -> (usize, u8) {
        if self.interleaved_i2s {
            // bitnet.cpp I2_S: 128-element chunks -> 32 bytes where lane k holds elements k*32..k*32+32.
            let chunk = pos / 128;
            let in_chunk = pos % 128;
            let lane = (in_chunk / 32) as u8;
            let byte_in_chunk = in_chunk % 32;
            (blk * (self.block_size as usize / 4) + chunk * 32 + byte_in_chunk, lane)
        } else {
            (blk * (self.block_size as usize / 4) + pos / 4, (pos % 4) as u8)
        }
    }

    /// Add-only ternary dot product (zero floating-point weight multiplications inside inner loop,
    /// SWAR `0b11` validation + branchless 4-accumulator reduction).
    pub fn dot_f32_add_only(
        &self,
        packed: &[u8],
        scales: &[f32],
        rhs: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let blk = self.block_size as usize;
        if rhs.len() % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::BitNet158),
                block_elems: blk,
                actual: rhs.len(),
            });
        }
        let n_blocks = rhs.len() / blk;
        let req_bytes = rhs.len() / 4;
        if packed.len() != req_bytes {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_bytes,
                actual: packed.len(),
            });
        }
        if scales.len() != n_blocks {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: n_blocks,
                actual: scales.len(),
            });
        }

        // Cold error locator called only when SWAR validation detects a reserved 0b11 code.
        #[cold]
        #[inline(never)]
        fn find_reserved_trit(slice: &[u8], base_byte: usize) -> QuantCodecError {
            for (i, &byte) in slice.iter().enumerate() {
                let bad = byte & (byte >> 1) & 0x55;
                if bad != 0 {
                    return QuantCodecError::InvalidTernaryCode {
                        byte_idx: base_byte + i,
                        lane: (bad.trailing_zeros() >> 1) as u8,
                    };
                }
            }
            QuantCodecError::InvalidTernaryCode {
                byte_idx: base_byte,
                lane: 0,
            }
        }

        // Branchless add-only helper: +r for 0b10, -r for 0b00, 0.0 for 0b01 (0 FP multiplies).
        #[inline(always)]
        fn apply_trit(code: u8, r: f32) -> f32 {
            let pos = if code == BitNet158Codec::CODE_POS_ONE { r } else { 0.0 };
            let neg = if code == BitNet158Codec::CODE_NEG_ONE { r } else { 0.0 };
            pos - neg
        }

        let mut total = 0.0f32;
        if self.interleaved_i2s {
            let chunks_per_blk = blk / 128;
            let bytes_per_blk = blk / 4;
            for b in 0..n_blocks {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let b_byte_base = b * bytes_per_blk;
                let b_rhs_base = b * blk;
                for c in 0..chunks_per_blk {
                    let p_base = b_byte_base + c * 32;
                    let r_base = b_rhs_base + c * 128;
                    let p32 = &packed[p_base..p_base + 32];
                    let r128 = &rhs[r_base..r_base + 128];

                    // 4x 64-bit SWAR check validates all 128 trits before entering the vector loop.
                    let mut any_bad = 0u64;
                    for q in 0..4 {
                        let w = u64::from_le_bytes([
                            p32[q * 8],
                            p32[q * 8 + 1],
                            p32[q * 8 + 2],
                            p32[q * 8 + 3],
                            p32[q * 8 + 4],
                            p32[q * 8 + 5],
                            p32[q * 8 + 6],
                            p32[q * 8 + 7],
                        ]);
                        any_bad |= w & (w >> 1) & 0x5555_5555_5555_5555;
                    }
                    if any_bad != 0 {
                        return Err(find_reserved_trit(p32, p_base));
                    }

                    // Bounds-check-free, early-exit-free branchless inner loop (LLVM AVX2-friendly).
                    let (r0, r1, r2, r3) = (
                        &r128[0..32],
                        &r128[32..64],
                        &r128[64..96],
                        &r128[96..128],
                    );
                    for i in 0..32 {
                        let byte = p32[i];
                        a0 += apply_trit(byte & 0x03, r0[i]);
                        a1 += apply_trit((byte >> 2) & 0x03, r1[i]);
                        a2 += apply_trit((byte >> 4) & 0x03, r2[i]);
                        a3 += apply_trit((byte >> 6) & 0x03, r3[i]);
                    }
                }
                total += ((a0 + a1) + (a2 + a3)) * scales[b];
            }
        } else {
            let bytes_per_blk = blk / 4;
            for b in 0..n_blocks {
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let b_byte_base = b * bytes_per_blk;
                let b_rhs_base = b * blk;
                let p_blk = &packed[b_byte_base..b_byte_base + bytes_per_blk];
                let r_blk = &rhs[b_rhs_base..b_rhs_base + blk];
                let mut any_bad = 0u8;
                for &byte in p_blk {
                    any_bad |= byte & (byte >> 1) & 0x55;
                }
                if any_bad != 0 {
                    return Err(find_reserved_trit(p_blk, b_byte_base));
                }
                for (i, &byte) in p_blk.iter().enumerate() {
                    let r_off = i * 4;
                    a0 += apply_trit(byte & 0x03, r_blk[r_off]);
                    a1 += apply_trit((byte >> 2) & 0x03, r_blk[r_off + 1]);
                    a2 += apply_trit((byte >> 4) & 0x03, r_blk[r_off + 2]);
                    a3 += apply_trit((byte >> 6) & 0x03, r_blk[r_off + 3]);
                }
                total += ((a0 + a1) + (a2 + a3)) * scales[b];
            }
        }
        Ok(total)
    }
}

impl QuantCodecPair for BitNet158Codec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(QuantScheme::BitNet158)
    }
    fn block_elements(&self) -> usize {
        self.block_size as usize
    }
    fn block_bytes(&self) -> usize {
        (self.block_size as usize) / 4
    }
    fn scale_storage_mode(&self) -> ScaleStorageMode {
        ScaleStorageMode::SplitScaleBuffer
    }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        let blk = self.block_size as usize;
        if numel % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::BitNet158),
                block_elems: blk,
                actual: numel,
            });
        }
        Ok(numel / 4)
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        let blk = self.block_size as usize;
        if numel % blk != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(QuantScheme::BitNet158),
                block_elems: blk,
                actual: numel,
            });
        }
        Ok(numel / blk)
    }
    fn encode_from_f32(
        &self,
        src: &[f32],
        dst: &mut [u8],
        s_out: &mut [f32],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(src.len())?;
        let req_s = self.required_scale_f32s(src.len())?;
        if dst.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: dst.len(),
            });
        }
        if s_out.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: s_out.len(),
            });
        }
        dst.fill(0);
        let blk = self.block_size as usize;
        for b in 0..req_s {
            let chunk = &src[b * blk..(b + 1) * blk];
            let scale = Self::compute_absmean_scale(chunk);
            s_out[b] = scale;
            let inv_s = 1.0 / scale;
            for (pos, &v) in chunk.iter().enumerate() {
                let q = round_f32_to_i32(v * inv_s, rnd, (b * blk + pos) as u64).clamp(-1, 1) as i8;
                let code = Self::encode_trit(q)?;
                let (byte_idx, lane) = self.elem_byte_lane(b, pos);
                dst[byte_idx] |= code << (lane * 2);
            }
        }
        Ok(())
    }
    fn decode_to_f32(
        &self,
        src: &[u8],
        scale: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(dst.len())?;
        let req_s = self.required_scale_f32s(dst.len())?;
        if src.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: src.len(),
            });
        }
        if scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: scale.len(),
            });
        }
        let blk = self.block_size as usize;
        for b in 0..req_s {
            let sf = scale[b];
            for pos in 0..blk {
                let (byte_idx, lane) = self.elem_byte_lane(b, pos);
                let code = (src[byte_idx] >> (lane * 2)) & 0x03;
                let trit = match code {
                    Self::CODE_NEG_ONE => -1.0f32,
                    Self::CODE_ZERO => 0.0f32,
                    Self::CODE_POS_ONE => 1.0f32,
                    _ => return Err(QuantCodecError::InvalidTernaryCode { byte_idx, lane }),
                };
                dst[b * blk + pos] = trit * sf;
            }
        }
        Ok(())
    }
    fn dot_f32(
        &self,
        q_lhs: &[u8],
        lhs_scale: &[f32],
        rhs_f32: &[f32],
    ) -> Result<f32, QuantCodecError> {
        self.dot_f32_add_only(q_lhs, lhs_scale, rhs_f32)
    }
}

// ============================================================================
// 7. QuantizedDotF32 (Zero-heap, zero-libm golden reference oracle)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantizedDotF32;

impl QuantizedDotF32 {
    pub fn dot_quant_f32(
        c: &dyn QuantCodecPair,
        ql: &[u8],
        sl: &[f32],
        rhs: &[f32],
    ) -> Result<f32, QuantCodecError> {
        c.dot_f32(ql, sl, rhs)
    }

    /// Reference f64-accumulated dot product using a 256-element stack scratch buffer (0 heap).
    pub fn dot_quant_f32_accum_f64(
        c: &dyn QuantCodecPair,
        ql: &[u8],
        sl: &[f32],
        rhs: &[f32],
    ) -> Result<f64, QuantCodecError> {
        let req_d = c.required_dst_bytes(rhs.len())?;
        let req_s = c.required_scale_f32s(rhs.len())?;
        if ql.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: ql.len(),
            });
        }
        if sl.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: sl.len(),
            });
        }
        let blk_e = c.block_elements();
        let blk_b = c.block_bytes();
        if blk_e == 0 || blk_e > 256 {
            return Ok(c.dot_f32(ql, sl, rhs)? as f64);
        }
        let n_blocks = rhs.len() / blk_e;
        let is_nvfp4 = matches!(
            c.storage_format(),
            StorageFormat::BlockQuantized(QuantScheme::Nvfp4E2M1)
        );
        let scales_per_block = if is_nvfp4 {
            1
        } else if n_blocks > 0 {
            req_s / n_blocks
        } else {
            0
        };

        let mut scratch = [0.0f32; 256];
        let mut acc = 0.0f64;
        for b in 0..n_blocks {
            let q_slice = &ql[b * blk_b..(b + 1) * blk_b];
            let dst_slice = &mut scratch[..blk_e];
            if is_nvfp4 {
                let s_pair = [sl[b], sl[n_blocks]];
                c.decode_to_f32(q_slice, &s_pair, dst_slice)?;
            } else {
                let s_slice = &sl[b * scales_per_block..(b + 1) * scales_per_block];
                c.decode_to_f32(q_slice, s_slice, dst_slice)?;
            }
            for i in 0..blk_e {
                acc += (dst_slice[i] as f64) * (rhs[b * blk_e + i] as f64);
            }
        }
        Ok(acc)
    }

    pub fn dot_quant_quant_f32(
        lc: &dyn QuantCodecPair,
        ql: &[u8],
        sl: &[f32],
        rc: &dyn QuantCodecPair,
        qr: &[u8],
        sr: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let lb = lc.block_bytes();
        let le = lc.block_elements();
        let rb = rc.block_bytes();
        let re = rc.block_elements();
        if lb == 0 || rb == 0 || ql.len() % lb != 0 || qr.len() % rb != 0 {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: lb,
                actual: ql.len(),
            });
        }
        let l_numel = (ql.len() / lb) * le;
        let r_numel = (qr.len() / rb) * re;
        if l_numel != r_numel {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: l_numel,
                actual: r_numel,
            });
        }
        // Stream in tiles of lcm(le, re) up to 256 elements on the stack.
        let mut step = if le >= re { le } else { re };
        while step % le != 0 || step % re != 0 {
            step += if le >= re { le } else { re };
        }
        if step > 256 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: None,
                block_elems: 256,
                actual: step,
            });
        }
        let l_is_nvfp4 = matches!(
            lc.storage_format(),
            StorageFormat::BlockQuantized(QuantScheme::Nvfp4E2M1)
        );
        let r_is_nvfp4 = matches!(
            rc.storage_format(),
            StorageFormat::BlockQuantized(QuantScheme::Nvfp4E2M1)
        );
        let l_blocks_total = l_numel / le;
        let r_blocks_total = r_numel / re;
        let l_spb = if l_is_nvfp4 {
            1
        } else if l_blocks_total > 0 {
            lc.required_scale_f32s(l_numel)? / l_blocks_total
        } else {
            0
        };
        let r_spb = if r_is_nvfp4 {
            1
        } else if r_blocks_total > 0 {
            rc.required_scale_f32s(r_numel)? / r_blocks_total
        } else {
            0
        };

        let mut l_buf = [0.0f32; 256];
        let mut r_buf = [0.0f32; 256];
        let mut acc = 0.0f64;
        let tiles = l_numel / step;
        for t in 0..tiles {
            let e_start = t * step;
            let lb_start = e_start / le;
            let lb_cnt = step / le;
            let rb_start = e_start / re;
            let rb_cnt = step / re;
            for b in 0..lb_cnt {
                let bi = lb_start + b;
                let dst = &mut l_buf[b * le..(b + 1) * le];
                let q = &ql[bi * lb..(bi + 1) * lb];
                if l_is_nvfp4 {
                    lc.decode_to_f32(q, &[sl[bi], sl[l_blocks_total]], dst)?;
                } else {
                    lc.decode_to_f32(q, &sl[bi * l_spb..(bi + 1) * l_spb], dst)?;
                }
            }
            for b in 0..rb_cnt {
                let bi = rb_start + b;
                let dst = &mut r_buf[b * re..(b + 1) * re];
                let q = &qr[bi * rb..(bi + 1) * rb];
                if r_is_nvfp4 {
                    rc.decode_to_f32(q, &[sr[bi], sr[r_blocks_total]], dst)?;
                } else {
                    rc.decode_to_f32(q, &sr[bi * r_spb..(bi + 1) * r_spb], dst)?;
                }
            }
            for i in 0..step {
                acc += (l_buf[i] as f64) * (r_buf[i] as f64);
            }
        }
        Ok(acc as f32)
    }

    pub fn dot_gguf_q8_0_pair(
        lhs: &[GgufQ8_0Block],
        rhs: &[GgufQ8_0Block],
    ) -> Result<f32, QuantCodecError> {
        if lhs.len() != rhs.len() {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: lhs.len(),
                actual: rhs.len(),
            });
        }
        let mut acc = 0.0f32;
        for (a, b) in lhs.iter().zip(rhs.iter()) {
            acc += a.dot_q8_0_i32(b);
        }
        Ok(acc)
    }

    pub fn dot_mx_view_f32(
        view: MicroscalingBlockView<'_>,
        rhs: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let expected = view.num_elements();
        if rhs.len() != expected {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected,
                actual: rhs.len(),
            });
        }
        let mut acc = 0.0f32;
        for b in 0..view.num_blocks {
            match view.scheme {
                QuantScheme::Mxfp4E2M1 => {
                    let d: &[u8; 16] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("16B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp4Codec::dot_f32_block(d, s, r);
                }
                QuantScheme::Nvfp4E2M1 => {
                    let d: &[u8; 8] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("8B");
                    let s = view.e4m3_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let sg = view.secondary_scale.ok_or(QuantCodecError::Microscaling(
                        MicroscalingError::MissingSecondaryScale {
                            scheme: QuantScheme::Nvfp4E2M1,
                        },
                    ))?;
                    let r: &[f32; 16] = rhs[b * 16..(b + 1) * 16].try_into().expect("16");
                    acc += Nvfp4TwoLevelCodec::dot_f32_block(d, s, sg, r);
                }
                QuantScheme::Mxfp6E2M3 => {
                    let d: &[u8; 24] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("24B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp6E2M3Codec::dot_f32_block(d, s, r);
                }
                QuantScheme::Mxfp6E3M2 => {
                    let d: &[u8; 24] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("24B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp6E3M2Codec::dot_f32_block(d, s, r);
                }
                QuantScheme::Mxfp8E4M3 => {
                    let d: &[u8; 32] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("32B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp8E4M3Codec::dot_f32_block(d, s, r);
                }
                QuantScheme::Mxfp8E5M2 => {
                    let d: &[u8; 32] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("32B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp8E5M2Codec::dot_f32_block(d, s, r);
                }
                other => {
                    return Err(QuantCodecError::Microscaling(
                        MicroscalingError::UnsupportedScheme(other),
                    ));
                }
            }
        }
        Ok(acc)
    }

    pub fn dot_mx_view_pair(
        lhs: MicroscalingBlockView<'_>,
        rhs: MicroscalingBlockView<'_>,
    ) -> Result<f32, QuantCodecError> {
        if lhs.num_elements() != rhs.num_elements() {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: lhs.num_elements(),
                actual: rhs.num_elements(),
            });
        }
        // Decode block-wise into 32-element stack scratch (handles 32-elem MX and 16-elem NVFP4).
        let mut l_buf = [0.0f32; 32];
        let mut r_buf = [0.0f32; 32];
        let n_chunks = lhs.num_elements() / 32;
        if lhs.num_elements() % 32 != 0 {
            // Single 16-element NVFP4 pair.
            let mut l16 = [0.0f32; 16];
            let mut r16 = [0.0f32; 16];
            Nvfp4TwoLevelCodec::decode_blocks(lhs, &mut l16)
                .map_err(QuantCodecError::Microscaling)?;
            Nvfp4TwoLevelCodec::decode_blocks(rhs, &mut r16)
                .map_err(QuantCodecError::Microscaling)?;
            let mut acc = 0.0f64;
            for i in 0..16 {
                acc += (l16[i] as f64) * (r16[i] as f64);
            }
            return Ok(acc as f32);
        }
        let mut acc = 0.0f64;
        for c in 0..n_chunks {
            let l_sub = if lhs.scheme == QuantScheme::Nvfp4E2M1 {
                lhs.slice_blocks(c * 2, 2)
            } else {
                lhs.slice_blocks(c, 1)
            }
            .map_err(QuantCodecError::Microscaling)?;
            let r_sub = if rhs.scheme == QuantScheme::Nvfp4E2M1 {
                rhs.slice_blocks(c * 2, 2)
            } else {
                rhs.slice_blocks(c, 1)
            }
            .map_err(QuantCodecError::Microscaling)?;
            decode_mx_view_into(l_sub, &mut l_buf)?;
            decode_mx_view_into(r_sub, &mut r_buf)?;
            for i in 0..32 {
                acc += (l_buf[i] as f64) * (r_buf[i] as f64);
            }
        }
        Ok(acc as f32)
    }

    /// Returns `(signal_energy, noise_energy)` in `f64` (zero `libm::log10` dependency).
    pub fn signal_noise_energy(ref_v: &[f32], rec_v: &[f32]) -> Result<(f64, f64), QuantCodecError> {
        if ref_v.len() != rec_v.len() {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: ref_v.len(),
                actual: rec_v.len(),
            });
        }
        let mut sig = 0.0f64;
        let mut noise = 0.0f64;
        for (&r, &q) in ref_v.iter().zip(rec_v.iter()) {
            let rf = r as f64;
            let diff = rf - (q as f64);
            sig += rf * rf;
            noise += diff * diff;
        }
        Ok((sig, noise))
    }
}

fn decode_mx_view_into(
    view: MicroscalingBlockView<'_>,
    dst: &mut [f32],
) -> Result<(), QuantCodecError> {
    match view.scheme {
        QuantScheme::Mxfp4E2M1 => Mxfp4Codec::decode_blocks(view, dst),
        QuantScheme::Nvfp4E2M1 => Nvfp4TwoLevelCodec::decode_blocks(view, dst),
        QuantScheme::Mxfp6E2M3 => Mxfp6E2M3Codec::decode_blocks(view, dst),
        QuantScheme::Mxfp6E3M2 => Mxfp6E3M2Codec::decode_blocks(view, dst),
        QuantScheme::Mxfp8E4M3 => Mxfp8E4M3Codec::decode_blocks(view, dst),
        QuantScheme::Mxfp8E5M2 => Mxfp8E5M2Codec::decode_blocks(view, dst),
        other => Err(MicroscalingError::UnsupportedScheme(other)),
    }
    .map_err(QuantCodecError::Microscaling)
}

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
