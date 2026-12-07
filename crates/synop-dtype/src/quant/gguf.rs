//! Module `007`: `GgufBlockCodec`, 7 anti-`E0793` `align(1)` wire blocks, and `GgufScaleUnpacker`.

use core::fmt;

use crate::format::StorageFormat;
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::quant::weight_only::{QuantCodecError, QuantCodecPair};
use crate::scalar::{ScalarCodec, F16};
use crate::softfloat::{Philox4x32, RoundingMode};

#[inline]
fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline]
fn round_f32_to_i32(x: f32, rnd: RoundingMode, key_salt: u64) -> i32 {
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

// ============================================================================
// 1. GgufQ4_0Block (18B, align 1, QK4_0 = 32, split-half nibbles)
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufQ4_0Block(pub [u8; 18]);

impl GgufQ4_0Block {
    pub const ZEROED: Self = Self([0u8; 18]);
    pub const BLOCK_ELEMS: usize = 32;
    pub const BLOCK_BYTES: usize = 18;

    pub const fn from_raw(b: [u8; 18]) -> Self {
        Self(b)
    }

    pub const fn to_raw(self) -> [u8; 18] {
        self.0
    }

    pub const fn d(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[0], self.0[1]]))
    }

    pub const fn set_d(&mut self, d: F16) {
        let b = d.to_bits().to_le_bytes();
        self.0[0] = b[0];
        self.0[1] = b[1];
    }

    pub fn qs(&self) -> &[u8; 16] {
        self.0[2..18].try_into().expect("fixed 16-byte slice")
    }

    pub const fn quant_at(&self, idx: usize) -> i8 {
        if idx < 16 {
            ((self.0[2 + idx] & 0x0F) as i8) - 8
        } else {
            (((self.0[2 + (idx - 16)] >> 4) & 0x0F) as i8) - 8
        }
    }

    pub fn encode_array(src: &[f32; 32], rnd: RoundingMode, idx: u64) -> Self {
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in src {
            let av = f32_abs(v);
            if av > amax {
                amax = av;
                max_signed = v;
            }
        }
        let d_f32 = max_signed / -8.0;
        let inv_d = if d_f32 != 0.0 { 1.0 / d_f32 } else { 0.0 };
        let mut blk = Self::ZEROED;
        blk.set_d(F16::from_f32_rounded(d_f32, RoundingMode::NearestEven, 0));
        for j in 0..16 {
            let q0 = round_f32_to_i32(src[j] * inv_d + 8.0, rnd, idx * 32 + j as u64).clamp(0, 15)
                as u8;
            let q1 = round_f32_to_i32(src[j + 16] * inv_d + 8.0, rnd, idx * 32 + (j + 16) as u64)
                .clamp(0, 15) as u8;
            blk.0[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
        blk
    }

    pub fn decode_array(&self, dst: &mut [f32; 32]) {
        let d = self.d().to_f32();
        for j in 0..16 {
            let byte = self.0[2 + j];
            dst[j] = (((byte & 0x0F) as i32) - 8) as f32 * d;
            dst[j + 16] = ((((byte >> 4) & 0x0F) as i32) - 8) as f32 * d;
        }
    }

    #[inline]
    pub fn dot_f32_array(&self, rhs: &[f32; 32]) -> f32 {
        let d = self.d().to_f32_const();
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for g in 0..4 {
            let j = g * 4;
            let b0 = self.0[2 + j];
            let b1 = self.0[2 + j + 1];
            let b2 = self.0[2 + j + 2];
            let b3 = self.0[2 + j + 3];
            s0 += (((b0 & 0x0F) as i32) - 8) as f32 * rhs[j]
                + (((b0 >> 4) as i32) - 8) as f32 * rhs[j + 16];
            s1 += (((b1 & 0x0F) as i32) - 8) as f32 * rhs[j + 1]
                + (((b1 >> 4) as i32) - 8) as f32 * rhs[j + 17];
            s2 += (((b2 & 0x0F) as i32) - 8) as f32 * rhs[j + 2]
                + (((b2 >> 4) as i32) - 8) as f32 * rhs[j + 18];
            s3 += (((b3 & 0x0F) as i32) - 8) as f32 * rhs[j + 3]
                + (((b3 >> 4) as i32) - 8) as f32 * rhs[j + 19];
        }
        ((s0 + s1) + (s2 + s3)) * d
    }
}

impl GgufBlockCodec for GgufQ4_0Block {
    const SCHEME: QuantScheme = QuantScheme::GgufQ4_0;
    const BLOCK_ELEMS: usize = 32;
    const BLOCK_BYTES: usize = 18;

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError> {
        let arr: [u8; 18] = raw
            .try_into()
            .map_err(|_| GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: 18,
                actual: raw.len(),
            })?;
        Ok(Self(arr))
    }
    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError> {
        let arr: &[f32; 32] =
            src.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 32,
                    actual: src.len(),
                })?;
        Ok(Self::encode_array(arr, rnd, block_idx))
    }
    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError> {
        let actual_elems = dst.len();
        let arr: &mut [f32; 32] =
            dst.try_into()
                .map_err(|_| GgufCodecError::OutputLenMismatch {
                    scheme: Self::SCHEME,
                    expected_elems: 32,
                    actual_elems,
                })?;
        self.decode_array(arr);
        Ok(())
    }
    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError> {
        let arr: &[f32; 32] =
            rhs.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 32,
                    actual: rhs.len(),
                })?;
        Ok(self.dot_f32_array(arr))
    }
}

// ============================================================================
// 2. GgufQ8_0Block (34B, align 1, QK8_0 = 32, symmetric [-127, 127])
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufQ8_0Block(pub [u8; 34]);

impl GgufQ8_0Block {
    pub const ZEROED: Self = Self([0u8; 34]);
    pub const BLOCK_ELEMS: usize = 32;
    pub const BLOCK_BYTES: usize = 34;

    pub const fn from_raw(b: [u8; 34]) -> Self {
        Self(b)
    }

    pub const fn to_raw(self) -> [u8; 34] {
        self.0
    }

    pub const fn d(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[0], self.0[1]]))
    }

    pub const fn set_d(&mut self, d: F16) {
        let b = d.to_bits().to_le_bytes();
        self.0[0] = b[0];
        self.0[1] = b[1];
    }

    pub const fn quant_at(&self, idx: usize) -> i8 {
        self.0[2 + idx] as i8
    }

    pub const fn set_quant_at(&mut self, idx: usize, q: i8) {
        self.0[2 + idx] = q as u8;
    }

    pub fn encode_array(src: &[f32; 32], rnd: RoundingMode, idx: u64) -> Self {
        let mut amax = 0.0f32;
        for &v in src {
            let av = f32_abs(v);
            if av > amax {
                amax = av;
            }
        }
        let d_f32 = amax / 127.0;
        let inv_d = if d_f32 != 0.0 { 1.0 / d_f32 } else { 0.0 };
        let mut blk = Self::ZEROED;
        blk.set_d(F16::from_f32_rounded(d_f32, RoundingMode::NearestEven, 0));
        for (i, &v) in src.iter().enumerate() {
            let q = round_f32_to_i32(v * inv_d, rnd, idx * 32 + i as u64).clamp(-127, 127) as i8;
            blk.set_quant_at(i, q);
        }
        blk
    }

    pub fn decode_array(&self, dst: &mut [f32; 32]) {
        let d = self.d().to_f32();
        for (i, out) in dst.iter_mut().enumerate() {
            *out = (self.quant_at(i) as f32) * d;
        }
    }

    #[inline]
    pub fn dot_f32_array(&self, rhs: &[f32; 32]) -> f32 {
        let d = self.d().to_f32_const();
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for g in 0..8 {
            let i = g * 4;
            s0 += (self.0[2 + i] as i8 as f32) * rhs[i];
            s1 += (self.0[2 + i + 1] as i8 as f32) * rhs[i + 1];
            s2 += (self.0[2 + i + 2] as i8 as f32) * rhs[i + 2];
            s3 += (self.0[2 + i + 3] as i8 as f32) * rhs[i + 3];
        }
        ((s0 + s1) + (s2 + s3)) * d
    }

    pub fn dot_q8_0_i32(&self, rhs: &Self) -> f32 {
        let mut sum_i32 = 0i32;
        for i in 0..32 {
            sum_i32 += (self.quant_at(i) as i32) * (rhs.quant_at(i) as i32);
        }
        (sum_i32 as f32) * (self.d().to_f32() * rhs.d().to_f32())
    }
}

impl GgufBlockCodec for GgufQ8_0Block {
    const SCHEME: QuantScheme = QuantScheme::GgufQ8_0;
    const BLOCK_ELEMS: usize = 32;
    const BLOCK_BYTES: usize = 34;

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError> {
        let arr: [u8; 34] = raw
            .try_into()
            .map_err(|_| GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: 34,
                actual: raw.len(),
            })?;
        Ok(Self(arr))
    }
    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError> {
        let arr: &[f32; 32] =
            src.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 32,
                    actual: src.len(),
                })?;
        Ok(Self::encode_array(arr, rnd, block_idx))
    }
    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError> {
        let actual_elems = dst.len();
        let arr: &mut [f32; 32] =
            dst.try_into()
                .map_err(|_| GgufCodecError::OutputLenMismatch {
                    scheme: Self::SCHEME,
                    expected_elems: 32,
                    actual_elems,
                })?;
        self.decode_array(arr);
        Ok(())
    }
    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError> {
        let arr: &[f32; 32] =
            rhs.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 32,
                    actual: rhs.len(),
                })?;
        Ok(self.dot_f32_array(arr))
    }
}

// ============================================================================
// 3. GgufIq4NlBlock (18B, align 1, QK4_NL = 32, split-half -> KVALUES_IQ4NL)
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufIq4NlBlock(pub [u8; 18]);

impl GgufIq4NlBlock {
    pub const ZEROED: Self = Self([0u8; 18]);
    pub const BLOCK_ELEMS: usize = 32;
    pub const BLOCK_BYTES: usize = 18;

    pub const fn d(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[0], self.0[1]]))
    }

    pub const fn set_d(&mut self, d: F16) {
        let b = d.to_bits().to_le_bytes();
        self.0[0] = b[0];
        self.0[1] = b[1];
    }

    pub fn qs(&self) -> &[u8; 16] {
        self.0[2..18].try_into().expect("fixed 16-byte slice")
    }

    pub const fn lut_value_at(&self, idx: usize) -> i8 {
        let nib = if idx < 16 {
            self.0[2 + idx] & 0x0F
        } else {
            (self.0[2 + (idx - 16)] >> 4) & 0x0F
        };
        GgufScaleUnpacker::iq4nl_value(nib)
    }

    pub fn encode_array(src: &[f32; 32], _rnd: RoundingMode, _idx: u64) -> Self {
        let mut amax = 0.0f32;
        for &v in src {
            let av = f32_abs(v);
            if av > amax {
                amax = av;
            }
        }
        let d_f32 = amax / 127.0;
        let inv_d = if d_f32 != 0.0 { 1.0 / d_f32 } else { 0.0 };
        let mut blk = Self::ZEROED;
        blk.set_d(F16::from_f32_rounded(d_f32, RoundingMode::NearestEven, 0));
        for j in 0..16 {
            let c0 = GgufScaleUnpacker::iq4nl_nearest_code(src[j] * inv_d);
            let c1 = GgufScaleUnpacker::iq4nl_nearest_code(src[j + 16] * inv_d);
            blk.0[2 + j] = (c0 & 0x0F) | ((c1 & 0x0F) << 4);
        }
        blk
    }

    pub fn decode_array(&self, dst: &mut [f32; 32]) {
        let d = self.d().to_f32();
        for j in 0..16 {
            let byte = self.0[2 + j];
            dst[j] = (GgufScaleUnpacker::iq4nl_value(byte & 0x0F) as f32) * d;
            dst[j + 16] = (GgufScaleUnpacker::iq4nl_value(byte >> 4) as f32) * d;
        }
    }

    pub fn dot_f32_array(&self, rhs: &[f32; 32]) -> f32 {
        let d = self.d().to_f32();
        let mut acc = 0.0f32;
        for j in 0..16 {
            let byte = self.0[2 + j];
            let v0 = GgufScaleUnpacker::iq4nl_value(byte & 0x0F) as f32;
            let v1 = GgufScaleUnpacker::iq4nl_value(byte >> 4) as f32;
            acc += v0 * rhs[j] + v1 * rhs[j + 16];
        }
        acc * d
    }
}

impl GgufBlockCodec for GgufIq4NlBlock {
    const SCHEME: QuantScheme = QuantScheme::GgufIq4Nl;
    const BLOCK_ELEMS: usize = 32;
    const BLOCK_BYTES: usize = 18;

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError> {
        let arr: [u8; 18] = raw
            .try_into()
            .map_err(|_| GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: 18,
                actual: raw.len(),
            })?;
        Ok(Self(arr))
    }
    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError> {
        let arr: &[f32; 32] =
            src.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 32,
                    actual: src.len(),
                })?;
        Ok(Self::encode_array(arr, rnd, block_idx))
    }
    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError> {
        let actual_elems = dst.len();
        let arr: &mut [f32; 32] =
            dst.try_into()
                .map_err(|_| GgufCodecError::OutputLenMismatch {
                    scheme: Self::SCHEME,
                    expected_elems: 32,
                    actual_elems,
                })?;
        self.decode_array(arr);
        Ok(())
    }
    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError> {
        let arr: &[f32; 32] =
            rhs.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 32,
                    actual: rhs.len(),
                })?;
        Ok(self.dot_f32_array(arr))
    }
}

// ============================================================================
// 4. GgufQ4KBlock (144B, align 1, QK_K = 256, 6-bit packed scales)
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufQ4KBlock(pub [u8; 144]);

impl GgufQ4KBlock {
    pub const ZEROED: Self = Self([0u8; 144]);
    pub const BLOCK_ELEMS: usize = 256;
    pub const BLOCK_BYTES: usize = 144;

    pub const fn d(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[0], self.0[1]]))
    }

    pub const fn dmin(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[2], self.0[3]]))
    }

    pub const fn set_dm(&mut self, d: F16, dmin: F16) {
        let db = d.to_bits().to_le_bytes();
        let mb = dmin.to_bits().to_le_bytes();
        self.0[0] = db[0];
        self.0[1] = db[1];
        self.0[2] = mb[0];
        self.0[3] = mb[1];
    }

    pub fn packed_scales(&self) -> &[u8; 12] {
        self.0[4..16].try_into().expect("fixed 12-byte slice")
    }

    pub fn subblock_scale_min(&self, sub: usize) -> Result<(u8, u8), GgufCodecError> {
        if sub >= 8 {
            return Err(GgufCodecError::SubBlockIndexOutOfRange {
                index: sub,
                max_exclusive: 8,
            });
        }
        Ok(GgufScaleUnpacker::unpack_k4(sub, self.packed_scales()))
    }

    pub fn qs(&self) -> &[u8; 128] {
        self.0[16..144].try_into().expect("fixed 128-byte slice")
    }

    pub fn encode_array(src: &[f32; 256], rnd: RoundingMode, idx: u64) -> Self {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let chunk = &src[j * 32..(j + 1) * 32];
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
            let min_pos = if mn < 0.0 { -mn } else { 0.0 };
            let span = (mx + min_pos).max(0.0);
            let sc = span / 15.0;
            sub_scales[j] = sc;
            sub_mins[j] = min_pos;
            if sc > max_scale {
                max_scale = sc;
            }
            if min_pos > max_min {
                max_min = min_pos;
            }
        }

        let d_f32 = max_scale / 63.0;
        let dmin_f32 = max_min / 63.0;
        let d_h = F16::from_f32_rounded(d_f32, RoundingMode::NearestEven, 0);
        let dmin_h = F16::from_f32_rounded(dmin_f32, RoundingMode::NearestEven, 0);
        let d_eff = d_h.to_f32();
        let dmin_eff = dmin_h.to_f32();
        let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_dmin = if dmin_eff != 0.0 { 1.0 / dmin_eff } else { 0.0 };

        let mut sc6 = [0u8; 8];
        let mut mn6 = [0u8; 8];
        for j in 0..8 {
            sc6[j] = round_f32_to_i32(sub_scales[j] * inv_d, rnd, idx * 16 + j as u64).clamp(0, 63)
                as u8;
            mn6[j] = round_f32_to_i32(sub_mins[j] * inv_dmin, rnd, idx * 16 + (j + 8) as u64)
                .clamp(0, 63) as u8;
        }

        let mut blk = Self::ZEROED;
        blk.set_dm(d_h, dmin_h);
        let packed = GgufScaleUnpacker::pack_k4(&sc6, &mn6);
        blk.0[4..16].copy_from_slice(&packed);

        for g in 0..4 {
            let is0 = g * 2;
            let is1 = g * 2 + 1;
            let d0 = d_eff * (sc6[is0] as f32);
            let m0 = dmin_eff * (mn6[is0] as f32);
            let d1 = d_eff * (sc6[is1] as f32);
            let m1 = dmin_eff * (mn6[is1] as f32);
            let inv_d0 = if d0 != 0.0 { 1.0 / d0 } else { 0.0 };
            let inv_d1 = if d1 != 0.0 { 1.0 / d1 } else { 0.0 };
            for l in 0..32 {
                let x0 = src[g * 64 + l];
                let x1 = src[g * 64 + 32 + l];
                let q0 = round_f32_to_i32((x0 + m0) * inv_d0, rnd, idx * 256 + (g * 64 + l) as u64)
                    .clamp(0, 15) as u8;
                let q1 = round_f32_to_i32(
                    (x1 + m1) * inv_d1,
                    rnd,
                    idx * 256 + (g * 64 + 32 + l) as u64,
                )
                .clamp(0, 15) as u8;
                blk.0[16 + g * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        blk
    }

    pub fn decode_array(&self, dst: &mut [f32; 256]) {
        let d = self.d().to_f32();
        let dmin = self.dmin().to_f32();
        let (sc, mn) = GgufScaleUnpacker::unpack_k4_all(self.packed_scales());
        for g in 0..4 {
            let d0 = d * (sc[g * 2] as f32);
            let m0 = dmin * (mn[g * 2] as f32);
            let d1 = d * (sc[g * 2 + 1] as f32);
            let m1 = dmin * (mn[g * 2 + 1] as f32);
            for l in 0..32 {
                let q = self.0[16 + g * 32 + l];
                dst[g * 64 + l] = d0 * ((q & 0x0F) as f32) - m0;
                dst[g * 64 + 32 + l] = d1 * (((q >> 4) & 0x0F) as f32) - m1;
            }
        }
    }

    #[inline]
    pub fn dot_f32_array(&self, rhs: &[f32; 256]) -> f32 {
        let d = self.d().to_f32_const();
        let dmin = self.dmin().to_f32_const();
        let (sc, mn) = GgufScaleUnpacker::unpack_k4_all(self.packed_scales());
        let mut acc = 0.0f32;
        for g in 0..4 {
            let d0 = d * (sc[g * 2] as f32);
            let m0 = dmin * (mn[g * 2] as f32);
            let d1 = d * (sc[g * 2 + 1] as f32);
            let m1 = dmin * (mn[g * 2 + 1] as f32);
            let q_base = 16 + g * 32;
            let r0_base = g * 64;
            let r1_base = g * 64 + 32;
            let (mut qd0_a, mut qd0_b, mut sr0_a, mut sr0_b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut qd1_a, mut qd1_b, mut sr1_a, mut sr1_b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..16 {
                let l = k * 2;
                let qa = self.0[q_base + l];
                let qb = self.0[q_base + l + 1];
                let r0a = rhs[r0_base + l];
                let r0b = rhs[r0_base + l + 1];
                let r1a = rhs[r1_base + l];
                let r1b = rhs[r1_base + l + 1];
                qd0_a += ((qa & 0x0F) as f32) * r0a;
                qd0_b += ((qb & 0x0F) as f32) * r0b;
                sr0_a += r0a;
                sr0_b += r0b;
                qd1_a += ((qa >> 4) as f32) * r1a;
                qd1_b += ((qb >> 4) as f32) * r1b;
                sr1_a += r1a;
                sr1_b += r1b;
            }
            acc += d0 * (qd0_a + qd0_b) - m0 * (sr0_a + sr0_b)
                + d1 * (qd1_a + qd1_b)
                - m1 * (sr1_a + sr1_b);
        }
        acc
    }
}

impl GgufBlockCodec for GgufQ4KBlock {
    const SCHEME: QuantScheme = QuantScheme::GgufQ4_K;
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 144;

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError> {
        let arr: [u8; 144] = raw
            .try_into()
            .map_err(|_| GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: 144,
                actual: raw.len(),
            })?;
        Ok(Self(arr))
    }
    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError> {
        let arr: &[f32; 256] =
            src.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: src.len(),
                })?;
        Ok(Self::encode_array(arr, rnd, block_idx))
    }
    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError> {
        let actual_elems = dst.len();
        let arr: &mut [f32; 256] =
            dst.try_into()
                .map_err(|_| GgufCodecError::OutputLenMismatch {
                    scheme: Self::SCHEME,
                    expected_elems: 256,
                    actual_elems,
                })?;
        self.decode_array(arr);
        Ok(())
    }
    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError> {
        let arr: &[f32; 256] =
            rhs.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: rhs.len(),
                })?;
        Ok(self.dot_f32_array(arr))
    }
}

// ============================================================================
// 5. GgufQ5KBlock (176B, align 1, QK_K = 256, qh[32] BEFORE qs[128])
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufQ5KBlock(pub [u8; 176]);

impl GgufQ5KBlock {
    pub const ZEROED: Self = Self([0u8; 176]);
    pub const BLOCK_ELEMS: usize = 256;
    pub const BLOCK_BYTES: usize = 176;

    pub const fn d(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[0], self.0[1]]))
    }

    pub const fn dmin(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[2], self.0[3]]))
    }

    pub const fn set_dm(&mut self, d: F16, dmin: F16) {
        let db = d.to_bits().to_le_bytes();
        let mb = dmin.to_bits().to_le_bytes();
        self.0[0] = db[0];
        self.0[1] = db[1];
        self.0[2] = mb[0];
        self.0[3] = mb[1];
    }

    pub fn packed_scales(&self) -> &[u8; 12] {
        self.0[4..16].try_into().expect("fixed 12-byte slice")
    }

    pub fn qh(&self) -> &[u8; 32] {
        self.0[16..48].try_into().expect("fixed 32-byte slice")
    }

    pub fn qs(&self) -> &[u8; 128] {
        self.0[48..176].try_into().expect("fixed 128-byte slice")
    }

    pub fn encode_array(src: &[f32; 256], rnd: RoundingMode, idx: u64) -> Self {
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let chunk = &src[j * 32..(j + 1) * 32];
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
            let min_pos = if mn < 0.0 { -mn } else { 0.0 };
            let span = (mx + min_pos).max(0.0);
            let sc = span / 31.0;
            sub_scales[j] = sc;
            sub_mins[j] = min_pos;
            if sc > max_scale {
                max_scale = sc;
            }
            if min_pos > max_min {
                max_min = min_pos;
            }
        }

        let d_h = F16::from_f32_rounded(max_scale / 63.0, RoundingMode::NearestEven, 0);
        let dmin_h = F16::from_f32_rounded(max_min / 63.0, RoundingMode::NearestEven, 0);
        let d_eff = d_h.to_f32();
        let dmin_eff = dmin_h.to_f32();
        let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_dmin = if dmin_eff != 0.0 { 1.0 / dmin_eff } else { 0.0 };

        let mut sc6 = [0u8; 8];
        let mut mn6 = [0u8; 8];
        for j in 0..8 {
            sc6[j] = round_f32_to_i32(sub_scales[j] * inv_d, rnd, idx * 16 + j as u64).clamp(0, 63)
                as u8;
            mn6[j] = round_f32_to_i32(sub_mins[j] * inv_dmin, rnd, idx * 16 + (j + 8) as u64)
                .clamp(0, 63) as u8;
        }

        let mut blk = Self::ZEROED;
        blk.set_dm(d_h, dmin_h);
        blk.0[4..16].copy_from_slice(&GgufScaleUnpacker::pack_k4(&sc6, &mn6));

        for g in 0..4 {
            let is0 = g * 2;
            let is1 = g * 2 + 1;
            let d0 = d_eff * (sc6[is0] as f32);
            let m0 = dmin_eff * (mn6[is0] as f32);
            let d1 = d_eff * (sc6[is1] as f32);
            let m1 = dmin_eff * (mn6[is1] as f32);
            let inv_d0 = if d0 != 0.0 { 1.0 / d0 } else { 0.0 };
            let inv_d1 = if d1 != 0.0 { 1.0 / d1 } else { 0.0 };
            let u0 = 1u8 << is0;
            let u1 = 1u8 << is1;
            for l in 0..32 {
                let q0 = round_f32_to_i32(
                    (src[g * 64 + l] + m0) * inv_d0,
                    rnd,
                    idx * 256 + (g * 64 + l) as u64,
                )
                .clamp(0, 31) as u8;
                let q1 = round_f32_to_i32(
                    (src[g * 64 + 32 + l] + m1) * inv_d1,
                    rnd,
                    idx * 256 + (g * 64 + 32 + l) as u64,
                )
                .clamp(0, 31) as u8;
                blk.0[48 + g * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                if (q0 & 0x10) != 0 {
                    blk.0[16 + l] |= u0;
                }
                if (q1 & 0x10) != 0 {
                    blk.0[16 + l] |= u1;
                }
            }
        }
        blk
    }

    pub fn decode_array(&self, dst: &mut [f32; 256]) {
        let d = self.d().to_f32();
        let dmin = self.dmin().to_f32();
        let (sc, mn) = GgufScaleUnpacker::unpack_k4_all(self.packed_scales());
        for g in 0..4 {
            let is0 = g * 2;
            let is1 = g * 2 + 1;
            let d0 = d * (sc[is0] as f32);
            let m0 = dmin * (mn[is0] as f32);
            let d1 = d * (sc[is1] as f32);
            let m1 = dmin * (mn[is1] as f32);
            let u0 = 1u8 << is0;
            let u1 = 1u8 << is1;
            for l in 0..32 {
                let q = self.0[48 + g * 32 + l];
                let h = self.0[16 + l];
                let q0 = (q & 0x0F) + if (h & u0) != 0 { 16 } else { 0 };
                let q1 = ((q >> 4) & 0x0F) + if (h & u1) != 0 { 16 } else { 0 };
                dst[g * 64 + l] = d0 * (q0 as f32) - m0;
                dst[g * 64 + 32 + l] = d1 * (q1 as f32) - m1;
            }
        }
    }

    #[inline]
    pub fn dot_f32_array(&self, rhs: &[f32; 256]) -> f32 {
        let d = self.d().to_f32_const();
        let dmin = self.dmin().to_f32_const();
        let (sc, mn) = GgufScaleUnpacker::unpack_k4_all(self.packed_scales());
        let mut acc = 0.0f32;
        for g in 0..4 {
            let is0 = g * 2;
            let is1 = g * 2 + 1;
            let d0 = d * (sc[is0] as f32);
            let m0 = dmin * (mn[is0] as f32);
            let d1 = d * (sc[is1] as f32);
            let m1 = dmin * (mn[is1] as f32);
            let u0 = 1u8 << is0;
            let u1 = 1u8 << is1;
            let q_base = 48 + g * 32;
            let r0_base = g * 64;
            let r1_base = g * 64 + 32;
            let (mut qd0_a, mut qd0_b, mut sr0_a, mut sr0_b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut qd1_a, mut qd1_b, mut sr1_a, mut sr1_b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for k in 0..16 {
                let l = k * 2;
                let qa = self.0[q_base + l];
                let qb = self.0[q_base + l + 1];
                let ha = self.0[16 + l];
                let hb = self.0[16 + l + 1];
                let q0a = (qa & 0x0F) + if (ha & u0) != 0 { 16 } else { 0 };
                let q0b = (qb & 0x0F) + if (hb & u0) != 0 { 16 } else { 0 };
                let q1a = (qa >> 4) + if (ha & u1) != 0 { 16 } else { 0 };
                let q1b = (qb >> 4) + if (hb & u1) != 0 { 16 } else { 0 };
                let r0a = rhs[r0_base + l];
                let r0b = rhs[r0_base + l + 1];
                let r1a = rhs[r1_base + l];
                let r1b = rhs[r1_base + l + 1];
                qd0_a += (q0a as f32) * r0a;
                qd0_b += (q0b as f32) * r0b;
                sr0_a += r0a;
                sr0_b += r0b;
                qd1_a += (q1a as f32) * r1a;
                qd1_b += (q1b as f32) * r1b;
                sr1_a += r1a;
                sr1_b += r1b;
            }
            acc += d0 * (qd0_a + qd0_b) - m0 * (sr0_a + sr0_b)
                + d1 * (qd1_a + qd1_b)
                - m1 * (sr1_a + sr1_b);
        }
        acc
    }
}

impl GgufBlockCodec for GgufQ5KBlock {
    const SCHEME: QuantScheme = QuantScheme::GgufQ5_K;
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 176;

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError> {
        let arr: [u8; 176] = raw
            .try_into()
            .map_err(|_| GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: 176,
                actual: raw.len(),
            })?;
        Ok(Self(arr))
    }
    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError> {
        let arr: &[f32; 256] =
            src.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: src.len(),
                })?;
        Ok(Self::encode_array(arr, rnd, block_idx))
    }
    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError> {
        let actual_elems = dst.len();
        let arr: &mut [f32; 256] =
            dst.try_into()
                .map_err(|_| GgufCodecError::OutputLenMismatch {
                    scheme: Self::SCHEME,
                    expected_elems: 256,
                    actual_elems,
                })?;
        self.decode_array(arr);
        Ok(())
    }
    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError> {
        let arr: &[f32; 256] =
            rhs.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: rhs.len(),
                })?;
        Ok(self.dot_f32_array(arr))
    }
}

// ============================================================================
// 6. GgufQ6KBlock (210B, align 1, QK_K = 256, TRAILING d: F16 at [208..210])
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufQ6KBlock(pub [u8; 210]);

impl GgufQ6KBlock {
    pub const ZEROED: Self = Self([0u8; 210]);
    pub const BLOCK_ELEMS: usize = 256;
    pub const BLOCK_BYTES: usize = 210;

    pub const fn d(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[208], self.0[209]]))
    }

    pub const fn set_d(&mut self, d: F16) {
        let b = d.to_bits().to_le_bytes();
        self.0[208] = b[0];
        self.0[209] = b[1];
    }

    pub fn ql(&self) -> &[u8; 128] {
        self.0[0..128].try_into().expect("fixed 128-byte slice")
    }

    pub fn qh(&self) -> &[u8; 64] {
        self.0[128..192].try_into().expect("fixed 64-byte slice")
    }

    pub fn scale_at(&self, sub: usize) -> Result<i8, GgufCodecError> {
        if sub >= 16 {
            return Err(GgufCodecError::SubBlockIndexOutOfRange {
                index: sub,
                max_exclusive: 16,
            });
        }
        Ok(self.0[192 + sub] as i8)
    }

    pub fn encode_array(src: &[f32; 256], rnd: RoundingMode, idx: u64) -> Self {
        let mut sub_scales = [0.0f32; 16];
        let mut max_abs_scale = 0.0f32;
        for ib in 0..16 {
            let chunk = &src[ib * 16..(ib + 1) * 16];
            let mut amax = 0.0f32;
            for &v in chunk {
                let av = f32_abs(v);
                if av > amax {
                    amax = av;
                }
            }
            let sc = amax / 31.0;
            sub_scales[ib] = sc;
            if sc > max_abs_scale {
                max_abs_scale = sc;
            }
        }

        let d_h = F16::from_f32_rounded(max_abs_scale / 127.0, RoundingMode::NearestEven, 0);
        let d_eff = d_h.to_f32();
        let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };

        let mut blk = Self::ZEROED;
        blk.set_d(d_h);

        let mut sc_i8 = [0i8; 16];
        for ib in 0..16 {
            let s = round_f32_to_i32(sub_scales[ib] * inv_d, rnd, idx * 16 + ib as u64)
                .clamp(-127, 127) as i8;
            sc_i8[ib] = s;
            blk.0[192 + ib] = s as u8;
        }

        let mut quants = [32u8; 256];
        for ib in 0..16 {
            let scale = d_eff * (sc_i8[ib] as f32);
            let inv_s = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            for l in 0..16 {
                let i = ib * 16 + l;
                let q = (round_f32_to_i32(src[i] * inv_s, rnd, idx * 256 + i as u64) + 32)
                    .clamp(0, 63) as u8;
                quants[i] = q;
            }
        }

        // Exact GGML Q6_K packing: 2 halves of 128 elements.
        for half in 0..2 {
            let q_base = half * 128;
            let ql_base = half * 64;
            let qh_base = 128 + half * 32;
            for l in 0..32 {
                let q1 = quants[q_base + l];
                let q2 = quants[q_base + l + 32];
                let q3 = quants[q_base + l + 64];
                let q4 = quants[q_base + l + 96];
                blk.0[ql_base + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                blk.0[ql_base + 32 + l] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                blk.0[qh_base + l] = ((q1 >> 4) & 0x03)
                    | (((q2 >> 4) & 0x03) << 2)
                    | (((q3 >> 4) & 0x03) << 4)
                    | (((q4 >> 4) & 0x03) << 6);
            }
        }
        blk
    }

    pub fn decode_array(&self, dst: &mut [f32; 256]) {
        let d = self.d().to_f32();
        for half in 0..2 {
            let y_base = half * 128;
            let ql_base = half * 64;
            let qh_base = 128 + half * 32;
            let sc_base = 192 + half * 8;
            for l in 0..32 {
                let is = l / 16;
                let ql0 = self.0[ql_base + l];
                let ql1 = self.0[ql_base + 32 + l];
                let qh = self.0[qh_base + l];
                let q1 = (((ql0 & 0x0F) | ((qh & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = ((((ql0 >> 4) & 0x0F) | (((qh >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = ((((ql1 >> 4) & 0x0F) | (((qh >> 6) & 0x03) << 4)) as i32) - 32;
                dst[y_base + l] = d * (self.0[sc_base + is] as i8 as f32) * (q1 as f32);
                dst[y_base + l + 32] = d * (self.0[sc_base + is + 2] as i8 as f32) * (q2 as f32);
                dst[y_base + l + 64] = d * (self.0[sc_base + is + 4] as i8 as f32) * (q3 as f32);
                dst[y_base + l + 96] = d * (self.0[sc_base + is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }

    #[inline]
    pub fn dot_f32_array(&self, rhs: &[f32; 256]) -> f32 {
        let d = self.d().to_f32_const();
        let mut total = 0.0f32;
        for half in 0..2 {
            let y_base = half * 128;
            let ql_base = half * 64;
            let qh_base = 128 + half * 32;
            let sc_base = 192 + half * 8;
            for is in 0..2 {
                let l_start = is * 16;
                let sc0 = self.0[sc_base + is] as i8 as f32;
                let sc1 = self.0[sc_base + is + 2] as i8 as f32;
                let sc2 = self.0[sc_base + is + 4] as i8 as f32;
                let sc3 = self.0[sc_base + is + 6] as i8 as f32;
                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for k in 0..16 {
                    let l = l_start + k;
                    let ql0 = self.0[ql_base + l];
                    let ql1 = self.0[ql_base + 32 + l];
                    let qh = self.0[qh_base + l];
                    let q1 = (((ql0 & 0x0F) | ((qh & 0x03) << 4)) as i32) - 32;
                    let q2 = (((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)) as i32) - 32;
                    let q3 = (((ql0 >> 4) | (((qh >> 4) & 0x03) << 4)) as i32) - 32;
                    let q4 = (((ql1 >> 4) | (((qh >> 6) & 0x03) << 4)) as i32) - 32;
                    a0 += (q1 as f32) * rhs[y_base + l];
                    a1 += (q2 as f32) * rhs[y_base + l + 32];
                    a2 += (q3 as f32) * rhs[y_base + l + 64];
                    a3 += (q4 as f32) * rhs[y_base + l + 96];
                }
                total += sc0 * a0 + sc1 * a1 + sc2 * a2 + sc3 * a3;
            }
        }
        total * d
    }
}

impl GgufBlockCodec for GgufQ6KBlock {
    const SCHEME: QuantScheme = QuantScheme::GgufQ6_K;
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 210;

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError> {
        let arr: [u8; 210] = raw
            .try_into()
            .map_err(|_| GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: 210,
                actual: raw.len(),
            })?;
        Ok(Self(arr))
    }
    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError> {
        let arr: &[f32; 256] =
            src.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: src.len(),
                })?;
        Ok(Self::encode_array(arr, rnd, block_idx))
    }
    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError> {
        let actual_elems = dst.len();
        let arr: &mut [f32; 256] =
            dst.try_into()
                .map_err(|_| GgufCodecError::OutputLenMismatch {
                    scheme: Self::SCHEME,
                    expected_elems: 256,
                    actual_elems,
                })?;
        self.decode_array(arr);
        Ok(())
    }
    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError> {
        let arr: &[f32; 256] =
            rhs.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: rhs.len(),
                })?;
        Ok(self.dot_f32_array(arr))
    }
}

// ============================================================================
// 7. GgufIq2XxsBlock (66B, align 1, QK_K = 256, greedy encoder included)
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufIq2XxsBlock(pub [u8; 66]);

impl GgufIq2XxsBlock {
    pub const ZEROED: Self = Self([0u8; 66]);
    pub const BLOCK_ELEMS: usize = 256;
    pub const BLOCK_BYTES: usize = 66;

    pub const fn d(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[0], self.0[1]]))
    }

    pub const fn set_d(&mut self, d: F16) {
        let b = d.to_bits().to_le_bytes();
        self.0[0] = b[0];
        self.0[1] = b[1];
    }

    pub fn subblock_raw(&self, ib32: usize) -> Result<([u8; 4], u32), GgufCodecError> {
        if ib32 >= 8 {
            return Err(GgufCodecError::SubBlockIndexOutOfRange {
                index: ib32,
                max_exclusive: 8,
            });
        }
        let off = 2 + ib32 * 8;
        let grids = [
            self.0[off],
            self.0[off + 1],
            self.0[off + 2],
            self.0[off + 3],
        ];
        let aux = u32::from_le_bytes([
            self.0[off + 4],
            self.0[off + 5],
            self.0[off + 6],
            self.0[off + 7],
        ]);
        Ok((grids, aux))
    }

    pub fn encode_array_greedy(src: &[f32; 256], _rnd: RoundingMode, _idx: u64) -> Self {
        let mut blk = Self::ZEROED;
        let mut amax = 0.0f32;
        for &v in src {
            let av = f32_abs(v);
            if av > amax {
                amax = av;
            }
        }
        // Max representable magnitude in exact GGML iq2xxs_grid:
        // d * (0.5 + 15.0) * 0.25 * 43.0 (0x2b) = d * 166.625.
        let d_h = F16::from_f32_rounded(amax / 166.625, RoundingMode::NearestEven, 0);
        let d_eff = d_h.to_f32();
        blk.set_d(d_h);

        for ib32 in 0..8 {
            let base = ib32 * 32;
            let mut sub_amax = 0.0f32;
            for l in 0..32 {
                let av = f32_abs(src[base + l]);
                if av > sub_amax {
                    sub_amax = av;
                }
            }
            let sc_nibble = if d_eff > 0.0 {
                let raw = (sub_amax / (d_eff * 0.25 * 43.0) - 0.5).clamp(0.0, 15.0);
                (raw + 0.5) as u32
            } else {
                0u32
            }
            .min(15);

            let db = d_eff * (0.5 + sc_nibble as f32) * 0.25;
            let mut grids = [0u8; 4];
            let mut aux = sc_nibble << 28;

            for g in 0..4 {
                let g_base = base + g * 8;
                // Choose 7-bit sign code matching lanes 0..7 (lane 7 gets parity bit).
                let mut sign7 = 0u8;
                for l in 0..7 {
                    if src[g_base + l] < 0.0 {
                        sign7 |= 1u8 << l;
                    }
                }
                let signs = GgufScaleUnpacker::iq2xs_sign_mask(sign7);
                aux |= (sign7 as u32) << (g * 7);

                // Greedy search over 256 grid entries minimizing squared error.
                let mut best_g = 0u8;
                let mut best_err = f32::INFINITY;
                for cand in 0..=255u8 {
                    let mags = GgufScaleUnpacker::iq2xxs_grid_entry(cand);
                    let mut err = 0.0f32;
                    for l in 0..8 {
                        let s = if ((signs >> l) & 1) != 0 { -1.0 } else { 1.0 };
                        let rec = db * (mags[l] as f32) * s;
                        let diff = src[g_base + l] - rec;
                        err += diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        best_g = cand;
                    }
                }
                grids[g] = best_g;
            }

            let off = 2 + ib32 * 8;
            blk.0[off..off + 4].copy_from_slice(&grids);
            blk.0[off + 4..off + 8].copy_from_slice(&aux.to_le_bytes());
        }
        blk
    }

    pub fn decode_array(&self, dst: &mut [f32; 256]) {
        let d = self.d().to_f32();
        for ib32 in 0..8 {
            let (grids, aux) = self.subblock_raw(ib32).expect("ib32 < 8");
            let db = d * (0.5 + ((aux >> 28) as f32)) * 0.25;
            for g in 0..4 {
                let mags = GgufScaleUnpacker::iq2xxs_grid_entry(grids[g]);
                let sign7 = ((aux >> (g * 7)) & 0x7F) as u8;
                let signs = GgufScaleUnpacker::iq2xs_sign_mask(sign7);
                let out_base = ib32 * 32 + g * 8;
                for l in 0..8 {
                    let s = if ((signs >> l) & 1) != 0 { -1.0 } else { 1.0 };
                    dst[out_base + l] = db * (mags[l] as f32) * s;
                }
            }
        }
    }

    #[inline]
    pub fn dot_f32_array(&self, rhs: &[f32; 256]) -> f32 {
        let d = self.d().to_f32_const();
        let mut total = 0.0f32;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux = u32::from_le_bytes([
                self.0[off + 4],
                self.0[off + 5],
                self.0[off + 6],
                self.0[off + 7],
            ]);
            let db = (0.5 + ((aux >> 28) as f32)) * 0.25;
            let mut sub_acc = 0.0f32;
            for g in 0..4 {
                let mags = GgufScaleUnpacker::iq2xxs_grid_entry(self.0[off + g]);
                let sign7 = ((aux >> (g * 7)) & 0x7F) as u8;
                let signs = GgufScaleUnpacker::iq2xs_sign_mask(sign7);
                let base = ib32 * 32 + g * 8;
                let mut g0 = 0.0f32;
                let mut g1 = 0.0f32;
                for l in 0..4 {
                    let s0 = (((signs >> (l * 2)) & 1) as u32) << 31;
                    let s1 = (((signs >> (l * 2 + 1)) & 1) as u32) << 31;
                    g0 += (mags[l * 2] as f32) * f32::from_bits(rhs[base + l * 2].to_bits() ^ s0);
                    g1 += (mags[l * 2 + 1] as f32)
                        * f32::from_bits(rhs[base + l * 2 + 1].to_bits() ^ s1);
                }
                sub_acc += g0 + g1;
            }
            total += db * sub_acc;
        }
        total * d
    }
}

impl GgufBlockCodec for GgufIq2XxsBlock {
    const SCHEME: QuantScheme = QuantScheme::GgufIq2Xxs;
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 66;

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError> {
        let arr: [u8; 66] = raw
            .try_into()
            .map_err(|_| GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: 66,
                actual: raw.len(),
            })?;
        Ok(Self(arr))
    }
    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError> {
        let arr: &[f32; 256] =
            src.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: src.len(),
                })?;
        Ok(Self::encode_array_greedy(arr, rnd, block_idx))
    }
    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError> {
        let actual_elems = dst.len();
        let arr: &mut [f32; 256] =
            dst.try_into()
                .map_err(|_| GgufCodecError::OutputLenMismatch {
                    scheme: Self::SCHEME,
                    expected_elems: 256,
                    actual_elems,
                })?;
        self.decode_array(arr);
        Ok(())
    }
    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError> {
        let arr: &[f32; 256] =
            rhs.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: rhs.len(),
                })?;
        Ok(self.dot_f32_array(arr))
    }
}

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
