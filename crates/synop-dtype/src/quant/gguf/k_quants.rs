//! 256-element GGUF K-Quant Super-Blocks (`GgufQ4KBlock`, `GgufQ5KBlock`, `GgufQ6KBlock`).

use crate::quant::spec::QuantScheme;
use crate::scalar::{ScalarCodec, F16};
use crate::softfloat::RoundingMode;

use super::{f32_abs, round_f32_to_i32, GgufBlockCodec, GgufCodecError, GgufScaleUnpacker};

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
        for (ib, &sc) in sc_i8.iter().enumerate() {
            let scale = d_eff * (sc as f32);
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

