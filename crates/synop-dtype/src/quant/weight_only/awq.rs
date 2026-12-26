//! AWQ INT4 Asymmetric Weight-Only Codec (`AwqInt4Codec`).

use crate::format::StorageFormat;
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::scalar::{ScalarCodec, F16};
use crate::softfloat::RoundingMode;

use super::{round_f32_to_i32, QuantCodecError, QuantCodecPair};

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
                for (k, nib) in nibs.iter_mut().enumerate() {
                    let i = w * 8 + k;
                    let q = (round_f32_to_i32(chunk[i] * inv_s, rnd, (g * grp + i) as u64)
                        + zero as i32)
                        .clamp(0, 15) as u8;
                    *nib = q;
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
                for (k, nib) in nibs.iter_mut().enumerate() {
                    let i = w * 8 + k;
                    *nib = (round_f32_to_i32(chunk[i] * inv_s, rnd, (g * grp + i) as u64)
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

