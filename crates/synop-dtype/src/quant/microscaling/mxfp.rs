//! OCP Microscaling Codecs (`Mxfp4Codec`, `Mxfp6E2M3Codec`, `Mxfp6E3M2Codec`, `Mxfp8E4M3Codec`, `Mxfp8E5M2Codec`).

use crate::format::StorageFormat;
use crate::fp8::F8E8M0FNU;
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::quant::weight_only::{QuantCodecError, QuantCodecPair};
use crate::softfloat::{FloatSpec, GenericSoftFloatEngine, RoundingMode};

use super::{
    compute_mx_e8m0_scale, encode_validated, MicroscalingBlockView, MicroscalingError,
    FP4_E2M1_LUT, FP6_E2M3_LUT, FP6_E3M2_LUT, FP8_E4M3FN_LUT, FP8_E5M2_LUT,
};

// ============================================================================
// 1. Mxfp4Codec (0B ZST, E2M1FN, 32 elems / 16B data + 1B E8M0)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mxfp4Codec;

impl Mxfp4Codec {
    pub const SCHEME: QuantScheme = QuantScheme::Mxfp4E2M1;
    pub const ELEM_SPEC: FloatSpec = FloatSpec::FP4_E2M1FN;
    pub const BLOCK_ELEMS: usize = 32;
    pub const BLOCK_DATA_BYTES: usize = 16;
    pub const EMAX_ELEM: i32 = 2;
    pub const MAX_ELEM_F32: f32 = 6.0;

    pub fn compute_e8m0_scale(blk: &[f32; 32], ties_away: bool) -> F8E8M0FNU {
        compute_mx_e8m0_scale(blk, Self::EMAX_ELEM, ties_away, false)
    }

    pub fn encode_block(
        src: &[f32; 32],
        dst: &mut [u8; 16],
        rnd: RoundingMode,
        idx: u64,
    ) -> F8E8M0FNU {
        let s = Self::compute_e8m0_scale(src, false);
        if s.is_nan() {
            *dst = [0u8; 16];
            return F8E8M0FNU::NAN;
        }
        let inv_s = 1.0 / s.to_f32_pow2();
        for i in 0..16 {
            let q0 = encode_validated(
                src[i * 2] * inv_s,
                Self::ELEM_SPEC,
                rnd,
                idx * 32 + (i * 2) as u64,
            );
            let q1 = encode_validated(
                src[i * 2 + 1] * inv_s,
                Self::ELEM_SPEC,
                rnd,
                idx * 32 + (i * 2 + 1) as u64,
            );
            dst[i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
        s
    }

    #[inline]
    pub fn decode_block(src: &[u8; 16], s: F8E8M0FNU, dst: &mut [f32; 32]) {
        if s.is_nan() {
            let nan = f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
            *dst = [nan; 32];
            return;
        }
        let sf = s.to_f32_pow2();
        for i in 0..16 {
            let b = src[i];
            dst[i * 2] = FP4_E2M1_LUT[(b & 0x0F) as usize] * sf;
            dst[i * 2 + 1] = FP4_E2M1_LUT[(b >> 4) as usize] * sf;
        }
    }

    pub fn encode_blocks(
        src: &[f32],
        d: &mut [u8],
        s: &mut [F8E8M0FNU],
        rnd: RoundingMode,
    ) -> Result<(), MicroscalingError> {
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
        for b in 0..n_blocks {
            let src_arr: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().expect("32 elems");
            let dst_arr: &mut [u8; 16] = (&mut d[b * 16..(b + 1) * 16]).try_into().expect("16B");
            s[b] = Self::encode_block(src_arr, dst_arr, rnd, b as u64);
        }
        Ok(())
    }

    pub fn decode_blocks(
        view: MicroscalingBlockView<'_>,
        dst: &mut [f32],
    ) -> Result<(), MicroscalingError> {
        if view.scheme != Self::SCHEME {
            return Err(MicroscalingError::UnsupportedScheme(view.scheme));
        }
        let expected_elems = view.num_elements();
        if dst.len() != expected_elems {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: expected_elems,
                actual: dst.len(),
            });
        }
        for b in 0..view.num_blocks {
            let blk: &[u8; 16] = view.block_data(b)?.try_into().expect("16B");
            let scale = view.e8m0_scale(b)?;
            let out: &mut [f32; 32] = (&mut dst[b * 32..(b + 1) * 32]).try_into().expect("32");
            Self::decode_block(blk, scale, out);
        }
        Ok(())
    }

    #[inline]
    pub fn dot_f32_block(src: &[u8; 16], s: F8E8M0FNU, rhs: &[f32; 32]) -> f32 {
        if s.is_nan() {
            return f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
        }
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for g in 0..8 {
            let b0 = src[g * 2];
            let b1 = src[g * 2 + 1];
            let base = g * 4;
            a0 += FP4_E2M1_LUT[(b0 & 0x0F) as usize] * rhs[base];
            a1 += FP4_E2M1_LUT[(b0 >> 4) as usize] * rhs[base + 1];
            a2 += FP4_E2M1_LUT[(b1 & 0x0F) as usize] * rhs[base + 2];
            a3 += FP4_E2M1_LUT[(b1 >> 4) as usize] * rhs[base + 3];
        }
        ((a0 + a1) + (a2 + a3)) * s.to_f32_pow2()
    }
}


// ============================================================================
// 4 & 5. Mxfp6E2M3Codec & Mxfp6E3M2Codec (0B ZST, 32 elems / 24B + 1B E8M0)
// ============================================================================

macro_rules! impl_mxfp6_codec {
    ($name:ident, $scheme:expr, $spec:expr, $lut:ident, $emax:expr, $max_f32:expr) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub struct $name;

        impl $name {
            pub const SCHEME: QuantScheme = $scheme;
            pub const ELEM_SPEC: FloatSpec = $spec;
            pub const BLOCK_ELEMS: usize = 32;
            pub const BLOCK_DATA_BYTES: usize = 24;
            pub const EMAX_ELEM: i32 = $emax;
            pub const MAX_ELEM_F32: f32 = $max_f32;

            #[inline(always)]
            pub const fn pack_4_to_3(vals: [u8; 4]) -> [u8; 3] {
                let v0 = vals[0] & 0x3F;
                let v1 = vals[1] & 0x3F;
                let v2 = vals[2] & 0x3F;
                let v3 = vals[3] & 0x3F;
                [
                    v0 | ((v1 & 0x03) << 6),
                    (v1 >> 2) | ((v2 & 0x0F) << 4),
                    (v2 >> 4) | (v3 << 2),
                ]
            }

            #[inline(always)]
            pub const fn unpack_3_to_4(bytes: [u8; 3]) -> [u8; 4] {
                let b0 = bytes[0];
                let b1 = bytes[1];
                let b2 = bytes[2];
                [
                    b0 & 0x3F,
                    ((b0 >> 6) | (b1 << 2)) & 0x3F,
                    ((b1 >> 4) | (b2 << 4)) & 0x3F,
                    (b2 >> 2) & 0x3F,
                ]
            }

            pub fn compute_e8m0_scale(blk: &[f32; 32], ties_away: bool) -> F8E8M0FNU {
                compute_mx_e8m0_scale(blk, Self::EMAX_ELEM, ties_away, false)
            }

            pub fn encode_block(
                src: &[f32; 32],
                dst: &mut [u8; 24],
                rnd: RoundingMode,
                idx: u64,
            ) -> F8E8M0FNU {
                let s = Self::compute_e8m0_scale(src, false);
                if s.is_nan() {
                    *dst = [0u8; 24];
                    return F8E8M0FNU::NAN;
                }
                let inv_s = 1.0 / s.to_f32_pow2();
                for g in 0..8 {
                    let mut q = [0u8; 4];
                    for k in 0..4 {
                        let e = g * 4 + k;
                        q[k] = encode_validated(
                            src[e] * inv_s,
                            Self::ELEM_SPEC,
                            rnd,
                            idx * 32 + e as u64,
                        );
                    }
                    let packed = Self::pack_4_to_3(q);
                    dst[g * 3..g * 3 + 3].copy_from_slice(&packed);
                }
                s
            }

            #[inline]
            pub fn decode_block(src: &[u8; 24], s: F8E8M0FNU, dst: &mut [f32; 32]) {
                if s.is_nan() {
                    let nan = f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
                    *dst = [nan; 32];
                    return;
                }
                let sf = s.to_f32_pow2();
                for g in 0..8 {
                    let vals = Self::unpack_3_to_4([src[g * 3], src[g * 3 + 1], src[g * 3 + 2]]);
                    let base = g * 4;
                    dst[base] = $lut[vals[0] as usize] * sf;
                    dst[base + 1] = $lut[vals[1] as usize] * sf;
                    dst[base + 2] = $lut[vals[2] as usize] * sf;
                    dst[base + 3] = $lut[vals[3] as usize] * sf;
                }
            }

            pub fn encode_blocks(
                src: &[f32],
                d: &mut [u8],
                s: &mut [F8E8M0FNU],
                rnd: RoundingMode,
            ) -> Result<(), MicroscalingError> {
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
                for b in 0..n_blocks {
                    let src_arr: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().expect("32");
                    let dst_arr: &mut [u8; 24] =
                        (&mut d[b * 24..(b + 1) * 24]).try_into().expect("24B");
                    s[b] = Self::encode_block(src_arr, dst_arr, rnd, b as u64);
                }
                Ok(())
            }

            pub fn decode_blocks(
                view: MicroscalingBlockView<'_>,
                dst: &mut [f32],
            ) -> Result<(), MicroscalingError> {
                if view.scheme != Self::SCHEME {
                    return Err(MicroscalingError::UnsupportedScheme(view.scheme));
                }
                let expected_elems = view.num_elements();
                if dst.len() != expected_elems {
                    return Err(MicroscalingError::DataBufferLenMismatch {
                        expected: expected_elems,
                        actual: dst.len(),
                    });
                }
                for b in 0..view.num_blocks {
                    let blk: &[u8; 24] = view.block_data(b)?.try_into().expect("24B");
                    let scale = view.e8m0_scale(b)?;
                    let out: &mut [f32; 32] =
                        (&mut dst[b * 32..(b + 1) * 32]).try_into().expect("32");
                    Self::decode_block(blk, scale, out);
                }
                Ok(())
            }

            #[inline]
            pub fn dot_f32_block(src: &[u8; 24], s: F8E8M0FNU, rhs: &[f32; 32]) -> f32 {
                if s.is_nan() {
                    return f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
                }
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for g in 0..8 {
                    let vals = Self::unpack_3_to_4([src[g * 3], src[g * 3 + 1], src[g * 3 + 2]]);
                    let base = g * 4;
                    a0 += $lut[vals[0] as usize] * rhs[base];
                    a1 += $lut[vals[1] as usize] * rhs[base + 1];
                    a2 += $lut[vals[2] as usize] * rhs[base + 2];
                    a3 += $lut[vals[3] as usize] * rhs[base + 3];
                }
                ((a0 + a1) + (a2 + a3)) * s.to_f32_pow2()
            }
        }
    };
}

impl_mxfp6_codec!(
    Mxfp6E2M3Codec,
    QuantScheme::Mxfp6E2M3,
    FloatSpec::FP6_E2M3FN,
    FP6_E2M3_LUT,
    2,
    7.5
);
impl_mxfp6_codec!(
    Mxfp6E3M2Codec,
    QuantScheme::Mxfp6E3M2,
    FloatSpec::FP6_E3M2FN,
    FP6_E3M2_LUT,
    4,
    28.0
);

// ============================================================================
// 6 & 7. Mxfp8E4M3Codec & Mxfp8E5M2Codec (0B ZST, 32 elems / 32B + 1B E8M0)
// ============================================================================

macro_rules! impl_mxfp8_codec {
    ($name:ident, $scheme:expr, $spec:expr, $lut:ident, $emax:expr, $max_f32:expr, $preserve_inf:expr) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub struct $name;

        impl $name {
            pub const SCHEME: QuantScheme = $scheme;
            pub const ELEM_SPEC: FloatSpec = $spec;
            pub const BLOCK_ELEMS: usize = 32;
            pub const BLOCK_DATA_BYTES: usize = 32;
            pub const EMAX_ELEM: i32 = $emax;
            pub const MAX_ELEM_F32: f32 = $max_f32;

            pub fn compute_e8m0_scale(blk: &[f32; 32], ties_away: bool) -> F8E8M0FNU {
                compute_mx_e8m0_scale(blk, Self::EMAX_ELEM, ties_away, $preserve_inf)
            }

            pub fn encode_block(
                src: &[f32; 32],
                dst: &mut [u8; 32],
                rnd: RoundingMode,
                idx: u64,
            ) -> F8E8M0FNU {
                let s = Self::compute_e8m0_scale(src, false);
                if s.is_nan() {
                    *dst = [0u8; 32];
                    return F8E8M0FNU::NAN;
                }
                let inv_s = 1.0 / s.to_f32_pow2();
                for i in 0..32 {
                    let scaled = if src[i].is_infinite() {
                        src[i]
                    } else {
                        src[i] * inv_s
                    };
                    dst[i] = encode_validated(scaled, Self::ELEM_SPEC, rnd, idx * 32 + i as u64);
                }
                s
            }

            #[inline]
            pub fn decode_block(src: &[u8; 32], s: F8E8M0FNU, dst: &mut [f32; 32]) {
                if s.is_nan() {
                    let nan = f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
                    *dst = [nan; 32];
                    return;
                }
                let sf = s.to_f32_pow2();
                for i in 0..32 {
                    dst[i] = $lut[src[i] as usize] * sf;
                }
            }

            pub fn encode_blocks(
                src: &[f32],
                d: &mut [u8],
                s: &mut [F8E8M0FNU],
                rnd: RoundingMode,
            ) -> Result<(), MicroscalingError> {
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
                for b in 0..n_blocks {
                    let src_arr: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().expect("32");
                    let dst_arr: &mut [u8; 32] =
                        (&mut d[b * 32..(b + 1) * 32]).try_into().expect("32B");
                    s[b] = Self::encode_block(src_arr, dst_arr, rnd, b as u64);
                }
                Ok(())
            }

            pub fn decode_blocks(
                view: MicroscalingBlockView<'_>,
                dst: &mut [f32],
            ) -> Result<(), MicroscalingError> {
                if view.scheme != Self::SCHEME {
                    return Err(MicroscalingError::UnsupportedScheme(view.scheme));
                }
                let expected_elems = view.num_elements();
                if dst.len() != expected_elems {
                    return Err(MicroscalingError::DataBufferLenMismatch {
                        expected: expected_elems,
                        actual: dst.len(),
                    });
                }
                for b in 0..view.num_blocks {
                    let blk: &[u8; 32] = view.block_data(b)?.try_into().expect("32B");
                    let scale = view.e8m0_scale(b)?;
                    let out: &mut [f32; 32] =
                        (&mut dst[b * 32..(b + 1) * 32]).try_into().expect("32");
                    Self::decode_block(blk, scale, out);
                }
                Ok(())
            }

            #[inline]
            pub fn dot_f32_block(src: &[u8; 32], s: F8E8M0FNU, rhs: &[f32; 32]) -> f32 {
                if s.is_nan() {
                    return f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
                }
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for g in 0..8 {
                    let base = g * 4;
                    a0 += $lut[src[base] as usize] * rhs[base];
                    a1 += $lut[src[base + 1] as usize] * rhs[base + 1];
                    a2 += $lut[src[base + 2] as usize] * rhs[base + 2];
                    a3 += $lut[src[base + 3] as usize] * rhs[base + 3];
                }
                ((a0 + a1) + (a2 + a3)) * s.to_f32_pow2()
            }
        }
    };
}

impl_mxfp8_codec!(
    Mxfp8E4M3Codec,
    QuantScheme::Mxfp8E4M3,
    FloatSpec::F8_E4M3FN,
    FP8_E4M3FN_LUT,
    8,
    448.0,
    false
);
impl_mxfp8_codec!(
    Mxfp8E5M2Codec,
    QuantScheme::Mxfp8E5M2,
    FloatSpec::F8_E5M2,
    FP8_E5M2_LUT,
    15,
    57344.0,
    true
);


// ============================================================================
// QuantCodecPair implementations for all 7 codecs in 008
// ============================================================================

macro_rules! impl_mx_quant_codec_pair {
    ($ty:ty, $blk_bytes:expr) => {
        impl QuantCodecPair for $ty {
            fn storage_format(&self) -> StorageFormat {
                StorageFormat::BlockQuantized(<$ty>::SCHEME)
            }
            fn block_elements(&self) -> usize {
                <$ty>::BLOCK_ELEMS
            }
            fn block_bytes(&self) -> usize {
                <$ty>::BLOCK_DATA_BYTES
            }
            fn scale_storage_mode(&self) -> ScaleStorageMode {
                ScaleStorageMode::SplitScaleBuffer
            }
            fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
                if numel % <$ty>::BLOCK_ELEMS != 0 {
                    return Err(QuantCodecError::UnalignedElementCount {
                        scheme: Some(<$ty>::SCHEME),
                        block_elems: <$ty>::BLOCK_ELEMS,
                        actual: numel,
                    });
                }
                let blocks = numel / <$ty>::BLOCK_ELEMS;
                blocks
                    .checked_mul(<$ty>::BLOCK_DATA_BYTES)
                    .ok_or(QuantCodecError::ByteSizeOverflow {
                        numel: numel as u64,
                    })
            }
            fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
                if numel % <$ty>::BLOCK_ELEMS != 0 {
                    return Err(QuantCodecError::UnalignedElementCount {
                        scheme: Some(<$ty>::SCHEME),
                        block_elems: <$ty>::BLOCK_ELEMS,
                        actual: numel,
                    });
                }
                Ok(numel / <$ty>::BLOCK_ELEMS)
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
                for b in 0..req_s {
                    let s_arr: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().expect("32");
                    let d_arr: &mut [u8; $blk_bytes] = (&mut dst
                        [b * $blk_bytes..(b + 1) * $blk_bytes])
                        .try_into()
                        .expect("blk_bytes");
                    let e8m0 = <$ty>::encode_block(s_arr, d_arr, rnd, b as u64);
                    s_out[b] = e8m0.to_f32_pow2();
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
                for b in 0..req_s {
                    let d_arr: &[u8; $blk_bytes] = src[b * $blk_bytes..(b + 1) * $blk_bytes]
                        .try_into()
                        .expect("blk_bytes");
                    let e8m0 = F8E8M0FNU::from_f32_ceil_pow2(scale[b]);
                    let out: &mut [f32; 32] =
                        (&mut dst[b * 32..(b + 1) * 32]).try_into().expect("32");
                    <$ty>::decode_block(d_arr, e8m0, out);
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
                let mut acc = 0.0f32;
                for b in 0..req_s {
                    let d_arr: &[u8; $blk_bytes] = q_lhs[b * $blk_bytes..(b + 1) * $blk_bytes]
                        .try_into()
                        .expect("blk_bytes");
                    let e8m0 = F8E8M0FNU::from_f32_ceil_pow2(lhs_scale[b]);
                    let r_arr: &[f32; 32] = rhs_f32[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += <$ty>::dot_f32_block(d_arr, e8m0, r_arr);
                }
                Ok(acc)
            }
        }
    };
}

impl_mx_quant_codec_pair!(Mxfp4Codec, 16);
impl_mx_quant_codec_pair!(Mxfp6E2M3Codec, 24);
impl_mx_quant_codec_pair!(Mxfp6E3M2Codec, 24);
impl_mx_quant_codec_pair!(Mxfp8E4M3Codec, 32);
impl_mx_quant_codec_pair!(Mxfp8E5M2Codec, 32);

