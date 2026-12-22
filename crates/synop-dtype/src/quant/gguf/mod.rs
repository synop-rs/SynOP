//! Module `007`: `GgufBlockCodec`, 7 anti-`E0793` `align(1)` wire blocks, and `GgufScaleUnpacker`.

use core::fmt;

use crate::format::StorageFormat;
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::quant::weight_only::{QuantCodecError, QuantCodecPair};
use crate::softfloat::{Philox4x32, RoundingMode};

#[inline]
pub(super) fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline]
pub(super) fn round_f32_to_i32(x: f32, rnd: RoundingMode, key_salt: u64) -> i32 {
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
            let u = Philox4x32::sample_unit_f32(key, key_salt);
            if u < frac {
                floor_i.saturating_add(1)
            } else {
                floor_i
            }
        }
    }
}

/// Trait implemented by all 7 GGUF inline wire-block codecs.
pub trait GgufBlockCodec: Copy + Send + Sync + 'static {
    const SCHEME: QuantScheme;
    const BLOCK_ELEMS: usize;
    const BLOCK_BYTES: usize;
    const SUPPORTS_ENCODE: bool = true;

    fn as_bytes(&self) -> &[u8];
    fn as_bytes_mut(&mut self) -> &mut [u8];

    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError>;

    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError>;

    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError>;

    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError>;

    fn encode_slice(src: &[f32], dst: &mut [u8], rnd: RoundingMode) -> Result<(), GgufCodecError> {
        if src.len() % Self::BLOCK_ELEMS != 0 {
            return Err(GgufCodecError::UnalignedElementCount {
                scheme: Self::SCHEME,
                block_elems: Self::BLOCK_ELEMS,
                actual: src.len(),
            });
        }
        let n_blocks = src.len() / Self::BLOCK_ELEMS;
        let expected_bytes = n_blocks * Self::BLOCK_BYTES;
        if dst.len() != expected_bytes {
            return Err(GgufCodecError::BufferLenMismatch {
                scheme: Self::SCHEME,
                expected_bytes,
                actual_bytes: dst.len(),
            });
        }
        for b in 0..n_blocks {
            let s_off = b * Self::BLOCK_ELEMS;
            let d_off = b * Self::BLOCK_BYTES;
            let blk = Self::encode_block(&src[s_off..s_off + Self::BLOCK_ELEMS], rnd, b as u64)?;
            dst[d_off..d_off + Self::BLOCK_BYTES].copy_from_slice(blk.as_bytes());
        }
        Ok(())
    }

    fn decode_slice(src: &[u8], dst: &mut [f32]) -> Result<(), GgufCodecError> {
        if src.len() % Self::BLOCK_BYTES != 0 {
            return Err(GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: Self::BLOCK_BYTES,
                actual: src.len(),
            });
        }
        let n_blocks = src.len() / Self::BLOCK_BYTES;
        let expected_elems = n_blocks * Self::BLOCK_ELEMS;
        if dst.len() != expected_elems {
            return Err(GgufCodecError::OutputLenMismatch {
                scheme: Self::SCHEME,
                expected_elems,
                actual_elems: dst.len(),
            });
        }
        for b in 0..n_blocks {
            let s_off = b * Self::BLOCK_BYTES;
            let d_off = b * Self::BLOCK_ELEMS;
            let blk = Self::from_bytes_slice(&src[s_off..s_off + Self::BLOCK_BYTES])?;
            blk.decode_block(&mut dst[d_off..d_off + Self::BLOCK_ELEMS])?;
        }
        Ok(())
    }
}

/// Shared pure-const LUTs and 6-bit K-quant scale packer/unpacker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GgufScaleUnpacker;

const fn build_ksigns_iq2xs() -> [u8; 128] {
    let mut table = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        let mut bits = i as u8;
        let parity = (bits.count_ones() as u8) & 1;
        bits |= parity << 7;
        table[i] = bits;
        i += 1;
    }
    table
}

/// Exact 256-entry GGML E8-lattice magnitude grid (`iq2xxs_grid` from `llama.cpp`).
const GGML_IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
];

impl GgufScaleUnpacker {
    /// Exact GGML `kvalues_iq4nl` non-linear 4-bit quantization table.
    pub const KVALUES_IQ4NL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];

    /// 128-entry even-parity 8-lane sign table (`ksigns_iq2xs`).
    pub const KSIGNS_IQ2XS: [u8; 128] = build_ksigns_iq2xs();

    /// Exact 256-entry GGML E8-lattice 8-lane magnitude grid (`iq2xxs_grid`).
    pub const IQ2XXS_GRID: [u64; 256] = GGML_IQ2XXS_GRID;

    /// Exact GGML `get_scale_min_k4(j, q, &sc, &m)`.
    pub const fn unpack_k4(sub_idx: usize, scales: &[u8; 12]) -> (u8, u8) {
        if sub_idx < 4 {
            let sc = scales[sub_idx] & 63;
            let m = scales[sub_idx + 4] & 63;
            (sc, m)
        } else {
            let j = sub_idx;
            let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
            let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
            (sc, m)
        }
    }

    /// Packs 8 6-bit scales (`0..=63`) and 8 6-bit mins (`0..=63`) into GGML's 12-byte layout.
    pub const fn pack_k4(scales_6b: &[u8; 8], mins_6b: &[u8; 8]) -> [u8; 12] {
        let mut out = [0u8; 12];
        let mut j = 0usize;
        while j < 4 {
            out[j] = (scales_6b[j] & 63) | (((scales_6b[j + 4] >> 4) & 0x03) << 6);
            out[j + 4] = (mins_6b[j] & 63) | (((mins_6b[j + 4] >> 4) & 0x03) << 6);
            out[j + 8] = (scales_6b[j + 4] & 0x0F) | ((mins_6b[j + 4] & 0x0F) << 4);
            j += 1;
        }
        out
    }

    pub const fn unpack_k4_all(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        let mut j = 0usize;
        while j < 8 {
            let (s, m) = Self::unpack_k4(j, scales);
            sc[j] = s;
            mn[j] = m;
            j += 1;
        }
        (sc, mn)
    }

    pub const fn iq4nl_value(nibble: u8) -> i8 {
        Self::KVALUES_IQ4NL[(nibble & 0x0F) as usize]
    }

    pub fn iq4nl_nearest_code(scaled_val: f32) -> u8 {
        let mut best_idx = 0u8;
        let mut best_err = f32::INFINITY;
        for (i, &kv) in Self::KVALUES_IQ4NL.iter().enumerate() {
            let err = f32_abs(scaled_val - kv as f32);
            if err < best_err {
                best_err = err;
                best_idx = i as u8;
            }
        }
        best_idx
    }

    pub const fn iq2xs_sign_mask(code7: u8) -> u8 {
        Self::KSIGNS_IQ2XS[(code7 & 0x7F) as usize]
    }

    pub const fn iq2xxs_grid_entry(idx: u8) -> [u8; 8] {
        Self::IQ2XXS_GRID[idx as usize].to_le_bytes()
    }
}

mod iq_quants;
mod k_quants;
mod legacy_q;

pub use iq_quants::GgufIq2XxsBlock;
pub use k_quants::{GgufQ4KBlock, GgufQ5KBlock, GgufQ6KBlock};
pub use legacy_q::{GgufIq4NlBlock, GgufQ4_0Block, GgufQ8_0Block};

// ============================================================================
// Direct QuantCodecPair implementations for all 7 GGUF ZEROED singletons
// ============================================================================

macro_rules! impl_gguf_quant_codec_pair {
    ($ty:ty) => {
        impl QuantCodecPair for $ty {
            fn storage_format(&self) -> StorageFormat {
                StorageFormat::BlockQuantized(<$ty as GgufBlockCodec>::SCHEME)
            }
            fn block_elements(&self) -> usize {
                <$ty as GgufBlockCodec>::BLOCK_ELEMS
            }
            fn block_bytes(&self) -> usize {
                <$ty as GgufBlockCodec>::BLOCK_BYTES
            }
            fn scale_storage_mode(&self) -> ScaleStorageMode {
                ScaleStorageMode::InlineInBlock
            }
            fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
                if numel % <$ty as GgufBlockCodec>::BLOCK_ELEMS != 0 {
                    return Err(QuantCodecError::UnalignedElementCount {
                        scheme: Some(<$ty as GgufBlockCodec>::SCHEME),
                        block_elems: <$ty as GgufBlockCodec>::BLOCK_ELEMS,
                        actual: numel,
                    });
                }
                let blocks = numel / <$ty as GgufBlockCodec>::BLOCK_ELEMS;
                blocks
                    .checked_mul(<$ty as GgufBlockCodec>::BLOCK_BYTES)
                    .ok_or(QuantCodecError::ByteSizeOverflow {
                        numel: numel as u64,
                    })
            }
            fn required_scale_f32s(&self, _numel: usize) -> Result<usize, QuantCodecError> {
                Ok(0)
            }
            fn encode_from_f32(
                &self,
                src: &[f32],
                dst: &mut [u8],
                _s_out: &mut [f32],
                rnd: RoundingMode,
            ) -> Result<(), QuantCodecError> {
                <$ty as GgufBlockCodec>::encode_slice(src, dst, rnd).map_err(QuantCodecError::Gguf)
            }
            fn decode_to_f32(
                &self,
                src: &[u8],
                _scale: &[f32],
                dst: &mut [f32],
            ) -> Result<(), QuantCodecError> {
                <$ty as GgufBlockCodec>::decode_slice(src, dst).map_err(QuantCodecError::Gguf)
            }
            fn dot_f32(
                &self,
                q_lhs: &[u8],
                _lhs_scale: &[f32],
                rhs_f32: &[f32],
            ) -> Result<f32, QuantCodecError> {
                let expected = self.required_dst_bytes(rhs_f32.len())?;
                if q_lhs.len() != expected {
                    return Err(QuantCodecError::DataBufferLenMismatch {
                        expected,
                        actual: q_lhs.len(),
                    });
                }
                let n_blocks = rhs_f32.len() / <$ty as GgufBlockCodec>::BLOCK_ELEMS;
                let mut acc = 0.0f32;
                for b in 0..n_blocks {
                    let b_off = b * <$ty as GgufBlockCodec>::BLOCK_BYTES;
                    let r_off = b * <$ty as GgufBlockCodec>::BLOCK_ELEMS;
                    let blk = <$ty as GgufBlockCodec>::from_bytes_slice(
                        &q_lhs[b_off..b_off + <$ty as GgufBlockCodec>::BLOCK_BYTES],
                    )
                    .map_err(QuantCodecError::Gguf)?;
                    acc += blk
                        .dot_f32_block(&rhs_f32[r_off..r_off + <$ty as GgufBlockCodec>::BLOCK_ELEMS])
                        .map_err(QuantCodecError::Gguf)?;
                }
                Ok(acc)
            }
        }
    };
}

impl_gguf_quant_codec_pair!(GgufQ4_0Block);
impl_gguf_quant_codec_pair!(GgufQ8_0Block);
impl_gguf_quant_codec_pair!(GgufIq4NlBlock);
impl_gguf_quant_codec_pair!(GgufQ4KBlock);
impl_gguf_quant_codec_pair!(GgufQ5KBlock);
impl_gguf_quant_codec_pair!(GgufQ6KBlock);
impl_gguf_quant_codec_pair!(GgufIq2XxsBlock);

/// Error returned by GGUF block codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufCodecError {
    InvalidBlockByteLen {
        scheme: QuantScheme,
        expected: usize,
        actual: usize,
    },
    UnalignedElementCount {
        scheme: QuantScheme,
        block_elems: usize,
        actual: usize,
    },
    BufferLenMismatch {
        scheme: QuantScheme,
        expected_bytes: usize,
        actual_bytes: usize,
    },
    OutputLenMismatch {
        scheme: QuantScheme,
        expected_elems: usize,
        actual_elems: usize,
    },
    SubBlockIndexOutOfRange {
        index: usize,
        max_exclusive: usize,
    },
    EncodeUnsupported(QuantScheme),
    NonFiniteScale {
        scheme: QuantScheme,
        block_idx: usize,
    },
}

impl fmt::Display for GgufCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidBlockByteLen {
                scheme,
                expected,
                actual,
            } => write!(
                f,
                "{scheme:?}: invalid block byte length (expected {expected}, got {actual})"
            ),
            Self::UnalignedElementCount {
                scheme,
                block_elems,
                actual,
            } => write!(
                f,
                "{scheme:?}: element count {actual} not aligned to {block_elems}"
            ),
            Self::BufferLenMismatch {
                scheme,
                expected_bytes,
                actual_bytes,
            } => write!(
                f,
                "{scheme:?}: buffer length mismatch (expected {expected_bytes}B, got {actual_bytes}B)"
            ),
            Self::OutputLenMismatch {
                scheme,
                expected_elems,
                actual_elems,
            } => write!(
                f,
                "{scheme:?}: output length mismatch (expected {expected_elems}, got {actual_elems})"
            ),
            Self::SubBlockIndexOutOfRange {
                index,
                max_exclusive,
            } => write!(
                f,
                "sub-block index {index} out of range [0..{max_exclusive})"
            ),
            Self::EncodeUnsupported(scheme) => {
                write!(f, "encoding unsupported for GGUF scheme {scheme:?}")
            }
            Self::NonFiniteScale { scheme, block_idx } => {
                write!(f, "{scheme:?}: non-finite scale at block {block_idx}")
            }
        }
    }
}

impl core::error::Error for GgufCodecError {}

// Gate 0 Anti-E0793 layout proofs (exact GGML sizes, align == 1).
const _: () = {
    assert!(core::mem::size_of::<GgufQ4_0Block>() == 18);
    assert!(core::mem::align_of::<GgufQ4_0Block>() == 1);
    assert!(core::mem::size_of::<GgufQ8_0Block>() == 34);
    assert!(core::mem::align_of::<GgufQ8_0Block>() == 1);
    assert!(core::mem::size_of::<GgufIq4NlBlock>() == 18);
    assert!(core::mem::align_of::<GgufIq4NlBlock>() == 1);
    assert!(core::mem::size_of::<GgufQ4KBlock>() == 144);
    assert!(core::mem::align_of::<GgufQ4KBlock>() == 1);
    assert!(core::mem::size_of::<GgufQ5KBlock>() == 176);
    assert!(core::mem::align_of::<GgufQ5KBlock>() == 1);
    assert!(core::mem::size_of::<GgufQ6KBlock>() == 210);
    assert!(core::mem::align_of::<GgufQ6KBlock>() == 1);
    assert!(core::mem::size_of::<GgufIq2XxsBlock>() == 66);
    assert!(core::mem::align_of::<GgufIq2XxsBlock>() == 1);
};
