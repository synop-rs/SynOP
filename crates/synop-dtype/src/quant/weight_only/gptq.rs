//! GPTQ INT4 Weight-Only Codec (`GptqInt4Codec`).

use crate::format::StorageFormat;
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::scalar::{ScalarCodec, F16};
use crate::softfloat::RoundingMode;

use super::{round_f32_to_i32, QuantCodecError, QuantCodecPair};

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
                for (bit_row, &nib) in nibs.iter().enumerate() {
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
                    dst[row * out_f + col] = ((nib as i32) - zp) as f32 * scale;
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
                for (k, nib) in nibs.iter_mut().enumerate() {
                    let i = w * 8 + k;
                    *nib = (round_f32_to_i32(chunk[i] * inv_s, rnd, (g * grp + i) as u64)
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
                for (k, nib) in nibs.iter_mut().enumerate() {
                    let i = w * 8 + k;
                    *nib = (round_f32_to_i32(chunk[i] * inv_s, rnd, (g * grp + i) as u64)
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

