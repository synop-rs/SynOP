//! Legacy 32-element GGUF Wire Blocks (`GgufQ4_0Block`, `GgufQ8_0Block`, `GgufIq4NlBlock`).

use crate::quant::spec::QuantScheme;
use crate::scalar::{ScalarCodec, F16};
use crate::softfloat::RoundingMode;

use super::{f32_abs, round_f32_to_i32, GgufBlockCodec, GgufCodecError, GgufScaleUnpacker};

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

