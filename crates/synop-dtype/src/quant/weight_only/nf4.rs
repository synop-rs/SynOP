//! NF4 Double-Quantization Codec (`Nf4DoubleQuantCodec`).

use crate::format::StorageFormat;
use crate::fp8::{Fp8Codec, F8E4M3FN};
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::scalar::ScalarCodec;
use crate::softfloat::RoundingMode;

use super::{f32_abs, QuantCodecError, QuantCodecPair};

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
        for (g, dq_slot) in dqs[..n_dq].iter_mut().enumerate() {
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
            *dq_slot = s2;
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

        for (g, dq_slot) in dqs[..n_dq].iter_mut().enumerate() {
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
            *dq_slot = s2;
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

