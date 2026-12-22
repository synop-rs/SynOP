//! NVIDIA Blackwell Two-Level NVFP4 Codec (`Nvfp4TwoLevelCodec`).

use crate::format::StorageFormat;
use crate::fp8::{Fp8Codec, F8E4M3FN};
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::quant::weight_only::{QuantCodecError, QuantCodecPair};
use crate::scalar::ScalarCodec;
use crate::softfloat::{FloatSpec, RoundingMode};

use super::{
    encode_validated, f32_abs, MicroscalingBlockView, MicroscalingError, FP4_E2M1_LUT,
};

// ============================================================================
// 2. Nvfp4TwoLevelCodec (0B ZST, 16 elems / 8B data + 1B E4M3FN + F32 global)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Nvfp4TwoLevelCodec;

impl Nvfp4TwoLevelCodec {
    pub const SCHEME: QuantScheme = QuantScheme::Nvfp4E2M1;
    pub const ELEM_SPEC: FloatSpec = FloatSpec::FP4_E2M1FN;
    pub const BLOCK_ELEMS: usize = 16;
    pub const BLOCK_DATA_BYTES: usize = 8;
    pub const FP4_MAX: f32 = 6.0;
    pub const E4M3_MAX: f32 = 448.0;
    pub const RANGE: f32 = 2688.0;

    pub fn compute_tensor_scale(src: &[f32]) -> Result<f32, MicroscalingError> {
        let mut amax = 0.0f32;
        for &v in src {
            if !v.is_finite() {
                return Err(MicroscalingError::InvalidTensorScale {
                    scale_bits: v.to_bits(),
                });
            }
            let av = f32_abs(v);
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            Ok(1.0)
        } else {
            Ok(amax / Self::RANGE)
        }
    }

    pub fn encode_blocks(
        src: &[f32],
        s_g: Option<f32>,
        d: &mut [u8],
        s: &mut [F8E4M3FN],
        rnd: RoundingMode,
    ) -> Result<f32, MicroscalingError> {
        if src.len() % Self::BLOCK_ELEMS != 0 {
            return Err(MicroscalingError::UnalignedElementCount {
                align_elems: Self::BLOCK_ELEMS,
                actual: src.len(),
            });
        }
        let n_blocks = src.len() / Self::BLOCK_ELEMS;
        let exp_d = n_blocks * Self::BLOCK_DATA_BYTES;
        if d.len() != exp_d {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: exp_d,
                actual: d.len(),
            });
        }
        if s.len() != n_blocks {
            return Err(MicroscalingError::ScaleBufferLenMismatch {
                expected: n_blocks,
                actual: s.len(),
            });
        }
        let s_global = match s_g {
            Some(v) => {
                if !v.is_finite() || v <= 0.0 {
                    return Err(MicroscalingError::InvalidTensorScale {
                        scale_bits: v.to_bits(),
                    });
                }
                v
            }
            None => Self::compute_tensor_scale(src)?,
        };

        for b in 0..n_blocks {
            let chunk = &src[b * 16..(b + 1) * 16];
            let mut blk_amax = 0.0f32;
            for &v in chunk {
                let av = f32_abs(v);
                if av > blk_amax {
                    blk_amax = av;
                }
            }
            let raw_local = blk_amax / (Self::FP4_MAX * s_global);
            let s_blk = F8E4M3FN::encode_f32(raw_local, RoundingMode::NearestEven, 0);
            s[b] = s_blk;
            let s_eff = s_blk.to_f32() * s_global;
            let inv_eff = if s_eff == 0.0 { 0.0 } else { 1.0 / s_eff };
            for i in 0..8 {
                let q0 = encode_validated(
                    chunk[i * 2] * inv_eff,
                    Self::ELEM_SPEC,
                    rnd,
                    (b as u64) * 16 + (i * 2) as u64,
                );
                let q1 = encode_validated(
                    chunk[i * 2 + 1] * inv_eff,
                    Self::ELEM_SPEC,
                    rnd,
                    (b as u64) * 16 + (i * 2 + 1) as u64,
                );
                d[b * 8 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        Ok(s_global)
    }

    #[inline]
    pub fn decode_block(src: &[u8; 8], s_blk: F8E4M3FN, s_g: f32, dst: &mut [f32; 16]) {
        let s_eff = s_blk.to_f32() * s_g;
        for i in 0..8 {
            let byte = src[i];
            dst[i * 2] = FP4_E2M1_LUT[(byte & 0x0F) as usize] * s_eff;
            dst[i * 2 + 1] = FP4_E2M1_LUT[(byte >> 4) as usize] * s_eff;
        }
    }

    pub fn decode_blocks(
        view: MicroscalingBlockView<'_>,
        dst: &mut [f32],
    ) -> Result<(), MicroscalingError> {
        if view.scheme != Self::SCHEME {
            return Err(MicroscalingError::UnsupportedScheme(view.scheme));
        }
        let s_g = view
            .secondary_scale
            .ok_or(MicroscalingError::MissingSecondaryScale {
                scheme: Self::SCHEME,
            })?;
        let expected_elems = view.num_elements();
        if dst.len() != expected_elems {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: expected_elems,
                actual: dst.len(),
            });
        }
        for b in 0..view.num_blocks {
            let blk: &[u8; 8] = view.block_data(b)?.try_into().expect("8B");
            let s_blk = view.e4m3_scale(b)?;
            let out: &mut [f32; 16] = (&mut dst[b * 16..(b + 1) * 16]).try_into().expect("16");
            Self::decode_block(blk, s_blk, s_g, out);
        }
        Ok(())
    }

    #[inline]
    pub fn dot_f32_block(src: &[u8; 8], s_blk: F8E4M3FN, s_g: f32, rhs: &[f32; 16]) -> f32 {
        let s_eff = s_blk.to_f32() * s_g;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for g in 0..4 {
            let b0 = src[g * 2];
            let b1 = src[g * 2 + 1];
            let base = g * 4;
            a0 += FP4_E2M1_LUT[(b0 & 0x0F) as usize] * rhs[base];
            a1 += FP4_E2M1_LUT[(b0 >> 4) as usize] * rhs[base + 1];
            a2 += FP4_E2M1_LUT[(b1 & 0x0F) as usize] * rhs[base + 2];
            a3 += FP4_E2M1_LUT[(b1 >> 4) as usize] * rhs[base + 3];
        }
        ((a0 + a1) + (a2 + a3)) * s_eff
    }
}


impl QuantCodecPair for Nvfp4TwoLevelCodec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(Self::SCHEME)
    }
    fn block_elements(&self) -> usize {
        Self::BLOCK_ELEMS
    }
    fn block_bytes(&self) -> usize {
        Self::BLOCK_DATA_BYTES
    }
    fn scale_storage_mode(&self) -> ScaleStorageMode {
        ScaleStorageMode::SplitTwoLevel
    }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        if numel % Self::BLOCK_ELEMS != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(Self::SCHEME),
                block_elems: Self::BLOCK_ELEMS,
                actual: numel,
            });
        }
        (numel / Self::BLOCK_ELEMS)
            .checked_mul(Self::BLOCK_DATA_BYTES)
            .ok_or(QuantCodecError::ByteSizeOverflow {
                numel: numel as u64,
            })
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        if numel % Self::BLOCK_ELEMS != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(Self::SCHEME),
                block_elems: Self::BLOCK_ELEMS,
                actual: numel,
            });
        }
        // `n_blocks` local E4M3FN scales (decoded to f32) + 1 trailing global `s_g`.
        Ok(numel / Self::BLOCK_ELEMS + 1)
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
        let n_blocks = src.len() / Self::BLOCK_ELEMS;
        let s_g = Self::compute_tensor_scale(src).map_err(QuantCodecError::Microscaling)?;
        for b in 0..n_blocks {
            let chunk = &src[b * 16..(b + 1) * 16];
            let mut blk_amax = 0.0f32;
            for &v in chunk {
                let av = f32_abs(v);
                if av > blk_amax {
                    blk_amax = av;
                }
            }
            let s_blk =
                F8E4M3FN::encode_f32(blk_amax / (Self::FP4_MAX * s_g), RoundingMode::NearestEven, 0);
            s_out[b] = s_blk.to_f32();
            let s_eff = s_blk.to_f32() * s_g;
            let inv_eff = if s_eff == 0.0 { 0.0 } else { 1.0 / s_eff };
            for i in 0..8 {
                let q0 = encode_validated(
                    chunk[i * 2] * inv_eff,
                    Self::ELEM_SPEC,
                    rnd,
                    (b as u64) * 16 + (i * 2) as u64,
                );
                let q1 = encode_validated(
                    chunk[i * 2 + 1] * inv_eff,
                    Self::ELEM_SPEC,
                    rnd,
                    (b as u64) * 16 + (i * 2 + 1) as u64,
                );
                dst[b * 8 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        s_out[n_blocks] = s_g;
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
        let n_blocks = dst.len() / Self::BLOCK_ELEMS;
        let s_g = scale[n_blocks];
        for b in 0..n_blocks {
            let blk: &[u8; 8] = src[b * 8..(b + 1) * 8].try_into().expect("8B");
            let s_blk = F8E4M3FN::encode_f32(scale[b], RoundingMode::NearestEven, 0);
            let out: &mut [f32; 16] = (&mut dst[b * 16..(b + 1) * 16]).try_into().expect("16");
            Self::decode_block(blk, s_blk, s_g, out);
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
        let n_blocks = rhs_f32.len() / Self::BLOCK_ELEMS;
        let s_g = lhs_scale[n_blocks];
        let mut acc = 0.0f32;
        for b in 0..n_blocks {
            let blk: &[u8; 8] = q_lhs[b * 8..(b + 1) * 8].try_into().expect("8B");
            let s_blk = F8E4M3FN::encode_f32(lhs_scale[b], RoundingMode::NearestEven, 0);
            let r_arr: &[f32; 16] = rhs_f32[b * 16..(b + 1) * 16].try_into().expect("16");
            acc += Self::dot_f32_block(blk, s_blk, s_g, r_arr);
        }
        Ok(acc)
    }
}

