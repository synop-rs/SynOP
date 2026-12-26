//! BitNet 1.58-bit Ternary Codec (`BitNet158Codec`).

use crate::format::StorageFormat;
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::softfloat::RoundingMode;

use super::{f32_abs, round_f32_to_i32, QuantCodecError, QuantCodecPair};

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
            for (b, &scale) in scales[..n_blocks].iter().enumerate() {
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
                total += ((a0 + a1) + (a2 + a3)) * scale;
            }
        } else {
            let bytes_per_blk = blk / 4;
            for (b, &scale) in scales[..n_blocks].iter().enumerate() {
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
                total += ((a0 + a1) + (a2 + a3)) * scale;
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

