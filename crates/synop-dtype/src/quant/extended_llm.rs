//! Extended LLM 1–4 Bit Quantization Codecs (9 additional schemes -> 26 total in `QuantScheme`):
//! - GGUF: `Q4_1`, `Q2_K`, `Q3_K`, `IQ4_XS`, `IQ3_XXS`, `IQ1_S`
//! - Weight-Only: `BnbFp4` (bitsandbytes FP4 E2M1 absmax), `HqqInt4`, `HqqInt2`
//! - Unscaled PyTorch 2.6+ `float4_e2m1fn_x2` packed FP4 helpers (`encode_fp4_e2m1_x2` / `decode_fp4_e2m1_x2`).
//!
//! All codecs are `#![no_std]`, `#![forbid(unsafe_code)]`, implement [`QuantCodecPair`]
//! (including `dot_f32`), and require zero `libm`.

use crate::format::StorageFormat;
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::quant::weight_only::{QuantCodecError, QuantCodecPair};
use crate::scalar::{ScalarCodec, F16};
use crate::softfloat::{FloatSpec, GenericSoftFloatEngine, RoundingMode};

/// Official llama.cpp non-linear 4-bit codebook (`KVALUES_IQ4NL`) shared by IQ4_NL & IQ4_XS.
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Official bitsandbytes 4-bit E2M1 normalized lookup table (`[-1.0, 1.0]`).
const BNB_FP4_LUT: [f32; 16] = [
    0.0, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, -0.0, -0.0625, -0.125, -0.25, -0.375, -0.5,
    -0.75, -1.0,
];

#[inline]
fn round_to_i32(x: f32) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

fn nearest_lut_idx(v: f32, lut: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &c) in lut.iter().enumerate() {
        let d = (v - c).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

#[inline]
fn f16_to_le(v: f32) -> [u8; 2] {
    F16::from_f32(v).to_bits().to_le_bytes()
}

#[inline]
fn f16_from_le(b0: u8, b1: u8) -> f32 {
    F16::from_bits(u16::from_le_bytes([b0, b1])).to_f32()
}

fn check_len(
    scheme: QuantScheme,
    n: usize,
    blk_elems: usize,
    blk_bytes: usize,
    buf_len: usize,
    need_scales: usize,
    scales_len: usize,
) -> Result<usize, QuantCodecError> {
    if n == 0 || n % blk_elems != 0 {
        return Err(QuantCodecError::UnalignedElementCount {
            scheme: Some(scheme),
            block_elems: blk_elems,
            actual: n,
        });
    }
    let blocks = n / blk_elems;
    if buf_len < blocks * blk_bytes {
        return Err(QuantCodecError::DataBufferLenMismatch {
            expected: blocks * blk_bytes,
            actual: buf_len,
        });
    }
    if scales_len < need_scales {
        return Err(QuantCodecError::ScaleBufferLenMismatch {
            expected: need_scales,
            actual: scales_len,
        });
    }
    Ok(blocks)
}

fn req_bytes(scheme: QuantScheme, numel: usize, blk_e: usize, blk_b: usize) -> Result<usize, QuantCodecError> {
    if numel % blk_e != 0 {
        return Err(QuantCodecError::UnalignedElementCount {
            scheme: Some(scheme),
            block_elems: blk_e,
            actual: numel,
        });
    }
    Ok((numel / blk_e) * blk_b)
}

fn req_scales(scheme: QuantScheme, numel: usize, blk_e: usize, per_blk: usize) -> Result<usize, QuantCodecError> {
    if numel % blk_e != 0 {
        return Err(QuantCodecError::UnalignedElementCount {
            scheme: Some(scheme),
            block_elems: blk_e,
            actual: numel,
        });
    }
    Ok((numel / blk_e) * per_blk)
}

// ============================================================================
// 1. GGUF Q4_1 (32 elems / 20B inline: d: f16, m: f16, qs: [u8; 16])
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct GgufQ4_1Codec;

impl GgufQ4_1Codec {
    pub const BLOCK_ELEMENTS: usize = 32;
    pub const BLOCK_BYTES: usize = 20;

    pub fn encode_block(src: &[f32; 32], dst: &mut [u8; 20]) {
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &x in src {
            if x < vmin { vmin = x; }
            if x > vmax { vmax = x; }
        }
        let d = (vmax - vmin) / 15.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        dst[0..2].copy_from_slice(&f16_to_le(d));
        dst[2..4].copy_from_slice(&f16_to_le(vmin));
        for j in 0..16 {
            let q0 = round_to_i32((src[j] - vmin) * inv_d).clamp(0, 15) as u8;
            let q1 = round_to_i32((src[j + 16] - vmin) * inv_d).clamp(0, 15) as u8;
            dst[4 + j] = q0 | (q1 << 4);
        }
    }

    pub fn decode_block(src: &[u8; 20], dst: &mut [f32; 32]) {
        let d = f16_from_le(src[0], src[1]);
        let m = f16_from_le(src[2], src[3]);
        for j in 0..16 {
            let b = src[4 + j];
            dst[j] = (b & 0x0F) as f32 * d + m;
            dst[j + 16] = (b >> 4) as f32 * d + m;
        }
    }
}

impl QuantCodecPair for GgufQ4_1Codec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(QuantScheme::GgufQ4_1)
    }
    fn block_elements(&self) -> usize { 32 }
    fn block_bytes(&self) -> usize { 20 }
    fn scale_storage_mode(&self) -> ScaleStorageMode { ScaleStorageMode::InlineInBlock }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        req_bytes(QuantScheme::GgufQ4_1, numel, 32, 20)
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        req_scales(QuantScheme::GgufQ4_1, numel, 32, 0)
    }
    fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], _scale: &mut [f32], _rnd: RoundingMode) -> Result<(), QuantCodecError> {
        let blocks = check_len(QuantScheme::GgufQ4_1, src.len(), 32, 20, dst.len(), 0, 0)?;
        for b in 0..blocks {
            let mut s = [0.0f32; 32];
            s.copy_from_slice(&src[b * 32..(b + 1) * 32]);
            let mut out = [0u8; 20];
            Self::encode_block(&s, &mut out);
            dst[b * 20..(b + 1) * 20].copy_from_slice(&out);
        }
        Ok(())
    }
    fn decode_to_f32(&self, src: &[u8], _scale: &[f32], dst: &mut [f32]) -> Result<(), QuantCodecError> {
        let blocks = check_len(QuantScheme::GgufQ4_1, dst.len(), 32, 20, src.len(), 0, 0)?;
        for b in 0..blocks {
            let mut inp = [0u8; 20];
            inp.copy_from_slice(&src[b * 20..(b + 1) * 20]);
            let mut out = [0.0f32; 32];
            Self::decode_block(&inp, &mut out);
            dst[b * 32..(b + 1) * 32].copy_from_slice(&out);
        }
        Ok(())
    }
    fn dot_f32(&self, q_lhs: &[u8], _lhs_scale: &[f32], rhs_f32: &[f32]) -> Result<f32, QuantCodecError> {
        let blocks = check_len(QuantScheme::GgufQ4_1, rhs_f32.len(), 32, 20, q_lhs.len(), 0, 0)?;
        let mut acc = 0.0f64;
        for b in 0..blocks {
            let mut inp = [0u8; 20];
            inp.copy_from_slice(&q_lhs[b * 20..(b + 1) * 20]);
            let mut dec = [0.0f32; 32];
            Self::decode_block(&inp, &mut dec);
            for i in 0..32 {
                acc += dec[i] as f64 * rhs_f32[b * 32 + i] as f64;
            }
        }
        Ok(acc as f32)
    }
}

macro_rules! impl_inline_256_codec {
    ($ty:ty, $scheme:expr, $bytes:expr) => {
        impl QuantCodecPair for $ty {
            fn storage_format(&self) -> StorageFormat {
                StorageFormat::BlockQuantized($scheme)
            }
            fn block_elements(&self) -> usize { 256 }
            fn block_bytes(&self) -> usize { $bytes }
            fn scale_storage_mode(&self) -> ScaleStorageMode { ScaleStorageMode::InlineInBlock }
            fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
                req_bytes($scheme, numel, 256, $bytes)
            }
            fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
                req_scales($scheme, numel, 256, 0)
            }
            fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], _scale: &mut [f32], _rnd: RoundingMode) -> Result<(), QuantCodecError> {
                let blocks = check_len($scheme, src.len(), 256, $bytes, dst.len(), 0, 0)?;
                for b in 0..blocks {
                    Self::encode_block(&src[b * 256..(b + 1) * 256], &mut dst[b * $bytes..(b + 1) * $bytes]);
                }
                Ok(())
            }
            fn decode_to_f32(&self, src: &[u8], _scale: &[f32], dst: &mut [f32]) -> Result<(), QuantCodecError> {
                let blocks = check_len($scheme, dst.len(), 256, $bytes, src.len(), 0, 0)?;
                for b in 0..blocks {
                    Self::decode_block(&src[b * $bytes..(b + 1) * $bytes], &mut dst[b * 256..(b + 1) * 256]);
                }
                Ok(())
            }
            fn dot_f32(&self, q_lhs: &[u8], _lhs_scale: &[f32], rhs_f32: &[f32]) -> Result<f32, QuantCodecError> {
                let blocks = check_len($scheme, rhs_f32.len(), 256, $bytes, q_lhs.len(), 0, 0)?;
                let mut acc = 0.0f64;
                let mut dec = [0.0f32; 256];
                for b in 0..blocks {
                    Self::decode_block(&q_lhs[b * $bytes..(b + 1) * $bytes], &mut dec);
                    for i in 0..256 {
                        acc += dec[i] as f64 * rhs_f32[b * 256 + i] as f64;
                    }
                }
                Ok(acc as f32)
            }
        }
    };
}

// ============================================================================
// 2. GGUF Q2_K (256 elems / 84B inline)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct GgufQ2KCodec;

impl GgufQ2KCodec {
    #[inline(never)]
    pub fn encode_block(src: &[f32], dst: &mut [u8]) {
        let mut sub_d = [0.0f32; 16];
        let mut sub_m = [0.0f32; 16];
        let mut max_d = 0.0f32;
        let mut max_m = 0.0f32;
        for g in 0..16 {
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for i in 0..16 {
                let x = src[g * 16 + i];
                if x < vmin { vmin = x; }
                if x > vmax { vmax = x; }
            }
            let m = if vmin < 0.0 { -vmin } else { 0.0 };
            let d = (vmax + m) / 3.0;
            sub_d[g] = d;
            sub_m[g] = m;
            if d > max_d { max_d = d; }
            if m > max_m { max_m = m; }
        }
        let d_super = max_d / 15.0;
        let dm_super = max_m / 15.0;
        let inv_ds = if d_super > 0.0 { 1.0 / d_super } else { 0.0 };
        let inv_ms = if dm_super > 0.0 { 1.0 / dm_super } else { 0.0 };
        dst[80..82].copy_from_slice(&f16_to_le(d_super));
        dst[82..84].copy_from_slice(&f16_to_le(dm_super));
        let d_eff_super = f16_from_le(dst[80], dst[81]);
        let dm_eff_super = f16_from_le(dst[82], dst[83]);
        for g in 0..16 {
            let sc = round_to_i32(sub_d[g] * inv_ds).clamp(0, 15) as u8;
            let mn = round_to_i32(sub_m[g] * inv_ms).clamp(0, 15) as u8;
            dst[g] = sc | (mn << 4);
            let dl = d_eff_super * sc as f32;
            let ml = dm_eff_super * mn as f32;
            let inv_dl = if dl > 0.0 { 1.0 / dl } else { 0.0 };
            for p in 0..4 {
                let mut byte = 0u8;
                for k in 0..4 {
                    let q = round_to_i32((src[g * 16 + p * 4 + k] + ml) * inv_dl).clamp(0, 3) as u8;
                    byte |= q << (k * 2);
                }
                dst[16 + g * 4 + p] = byte;
            }
        }
    }

    #[inline(never)]
    pub fn decode_block(src: &[u8], dst: &mut [f32]) {
        let d_super = f16_from_le(src[80], src[81]);
        let dm_super = f16_from_le(src[82], src[83]);
        for g in 0..16 {
            let sc = (src[g] & 0x0F) as f32;
            let mn = (src[g] >> 4) as f32;
            let dl = d_super * sc;
            let ml = dm_super * mn;
            for p in 0..4 {
                let byte = src[16 + g * 4 + p];
                for k in 0..4 {
                    let q = ((byte >> (k * 2)) & 0x3) as f32;
                    dst[g * 16 + p * 4 + k] = dl * q - ml;
                }
            }
        }
    }
}

impl_inline_256_codec!(GgufQ2KCodec, QuantScheme::GgufQ2_K, 84);

// ============================================================================
// 3. GGUF Q3_K (256 elems / 110B inline)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct GgufQ3KCodec;

impl GgufQ3KCodec {
    #[inline(never)]
    pub fn encode_block(src: &[f32], dst: &mut [u8]) {
        dst.fill(0);
        let mut sub_amax = [0.0f32; 16];
        let mut max_sub = 0.0f32;
        for g in 0..16 {
            let mut a = 0.0f32;
            for i in 0..16 {
                let v = src[g * 16 + i].abs();
                if v > a { a = v; }
            }
            sub_amax[g] = a / 4.0;
            if sub_amax[g] > max_sub { max_sub = sub_amax[g]; }
        }
        let d = max_sub / 31.0;
        dst[108..110].copy_from_slice(&f16_to_le(d));
        let d_eff = f16_from_le(dst[108], dst[109]);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let mut sc6 = [0u8; 16];
        for g in 0..16 {
            let qsc = round_to_i32(sub_amax[g] * inv_d).clamp(0, 31) as u8;
            sc6[g] = qsc + 32;
            let dl = d_eff * (sc6[g] as i32 - 32) as f32;
            let inv_dl = if dl > 0.0 { 1.0 / dl } else { 0.0 };
            for i in 0..16 {
                let idx = g * 16 + i;
                let q = round_to_i32(src[idx] * inv_dl).clamp(-4, 3) + 4;
                let lo2 = (q & 0x3) as u8;
                let hi1 = ((q >> 2) & 0x1) as u8;
                dst[32 + (idx >> 2)] |= lo2 << ((idx & 3) * 2);
                dst[idx >> 3] |= hi1 << (idx & 7);
            }
        }
        for (g, &s) in sc6.iter().enumerate() {
            let bit_pos = g * 6;
            let byte_i = bit_pos / 8;
            let bit_off = bit_pos % 8;
            let v = (s & 0x3F) as u16;
            dst[96 + byte_i] |= (v << bit_off) as u8;
            if bit_off > 2 {
                dst[96 + byte_i + 1] |= (v >> (8 - bit_off)) as u8;
            }
        }
    }

    #[inline(never)]
    pub fn decode_block(src: &[u8], dst: &mut [f32]) {
        let d = f16_from_le(src[108], src[109]);
        for g in 0..16 {
            let bit_pos = g * 6;
            let byte_i = bit_pos / 8;
            let bit_off = bit_pos % 8;
            let mut v = (src[96 + byte_i] as u16) >> bit_off;
            if bit_off > 2 {
                v |= (src[96 + byte_i + 1] as u16) << (8 - bit_off);
            }
            let sc = (v & 0x3F) as i32 - 32;
            let dl = d * sc as f32;
            for i in 0..16 {
                let idx = g * 16 + i;
                let lo2 = (src[32 + (idx >> 2)] >> ((idx & 3) * 2)) & 0x3;
                let hi1 = (src[idx >> 3] >> (idx & 7)) & 0x1;
                let q = ((lo2 | (hi1 << 2)) as i32) - 4;
                dst[idx] = dl * q as f32;
            }
        }
    }
}

impl_inline_256_codec!(GgufQ3KCodec, QuantScheme::GgufQ3_K, 110);

// ============================================================================
// 4. GGUF IQ4_XS (256 elems / 136B inline)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct GgufIq4XsCodec;

impl GgufIq4XsCodec {
    #[inline(never)]
    pub fn encode_block(src: &[f32], dst: &mut [u8]) {
        dst.fill(0);
        let mut sub_d = [0.0f32; 8];
        let mut max_d = 0.0f32;
        for g in 0..8 {
            let mut a = 0.0f32;
            for i in 0..32 {
                let v = src[g * 32 + i].abs();
                if v > a { a = v; }
            }
            sub_d[g] = a / 127.0;
            if sub_d[g] > max_d { max_d = sub_d[g]; }
        }
        let d = max_d / 31.0;
        dst[0..2].copy_from_slice(&f16_to_le(d));
        let d_eff = f16_from_le(dst[0], dst[1]);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let mut scales_h = 0u16;
        let mut lut_f = [0.0f32; 16];
        for k in 0..16 {
            lut_f[k] = KVALUES_IQ4NL[k] as f32;
        }
        for g in 0..8 {
            let ls = (round_to_i32(sub_d[g] * inv_d).clamp(0, 31) + 32) as u8;
            let lo = ls & 0x0F;
            let hi = (ls >> 4) & 0x03;
            dst[4 + (g >> 1)] |= lo << ((g & 1) * 4);
            scales_h |= (hi as u16) << (2 * g);
            let dl = d_eff * (ls as i32 - 32) as f32;
            let inv_dl = if dl > 0.0 { 1.0 / dl } else { 0.0 };
            for j in 0..16 {
                let q0 = nearest_lut_idx(src[g * 32 + j] * inv_dl, &lut_f) as u8;
                let q1 = nearest_lut_idx(src[g * 32 + j + 16] * inv_dl, &lut_f) as u8;
                dst[8 + g * 16 + j] = q0 | (q1 << 4);
            }
        }
        dst[2..4].copy_from_slice(&scales_h.to_le_bytes());
    }

    #[inline(never)]
    pub fn decode_block(src: &[u8], dst: &mut [f32]) {
        let d = f16_from_le(src[0], src[1]);
        let scales_h = u16::from_le_bytes([src[2], src[3]]);
        for g in 0..8 {
            let lo = (src[4 + (g >> 1)] >> ((g & 1) * 4)) & 0x0F;
            let hi = ((scales_h >> (2 * g)) & 0x03) as u8;
            let ls = ((hi << 4) | lo) as i32 - 32;
            let dl = d * ls as f32;
            for j in 0..16 {
                let b = src[8 + g * 16 + j];
                dst[g * 32 + j] = dl * KVALUES_IQ4NL[(b & 0x0F) as usize] as f32;
                dst[g * 32 + j + 16] = dl * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
            }
        }
    }
}

impl_inline_256_codec!(GgufIq4XsCodec, QuantScheme::GgufIq4Xs, 136);

// ============================================================================
// 5. GGUF IQ3_XXS (256 elems / 98B inline)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct GgufIq3XxsCodec;

impl GgufIq3XxsCodec {
    #[inline(never)]
    pub fn encode_block(src: &[f32], dst: &mut [u8]) {
        dst.fill(0);
        let mut amax = 0.0f32;
        for &x in src {
            let a = x.abs();
            if a > amax { amax = a; }
        }
        let d = amax / 3.5;
        dst[0..2].copy_from_slice(&f16_to_le(d));
        let d_eff = f16_from_le(dst[0], dst[1]);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        for (i, &x) in src[..256].iter().enumerate() {
            let q = round_to_i32(x * inv_d + 3.5).clamp(0, 7) as u16;
            let bp = i * 3;
            let bi = bp / 8;
            let bo = bp % 8;
            dst[2 + bi] |= (q << bo) as u8;
            if bo > 5 {
                dst[2 + bi + 1] |= (q >> (8 - bo)) as u8;
            }
        }
    }

    #[inline(never)]
    pub fn decode_block(src: &[u8], dst: &mut [f32]) {
        let d = f16_from_le(src[0], src[1]);
        for (i, out) in dst[..256].iter_mut().enumerate() {
            let bp = i * 3;
            let bi = bp / 8;
            let bo = bp % 8;
            let mut q = (src[2 + bi] as u16) >> bo;
            if bo > 5 {
                q |= (src[2 + bi + 1] as u16) << (8 - bo);
            }
            *out = d * ((q & 0x7) as f32 - 3.5);
        }
    }
}

impl_inline_256_codec!(GgufIq3XxsCodec, QuantScheme::GgufIq3Xxs, 98);

// ============================================================================
// 6. GGUF IQ1_S (256 elems / 50B inline)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct GgufIq1SCodec;

impl GgufIq1SCodec {
    #[inline(never)]
    pub fn encode_block(src: &[f32], dst: &mut [u8]) {
        dst.fill(0);
        let mut sub_mean = [0.0f32; 32];
        let mut max_m = 0.0f32;
        for g in 0..32 {
            let mut s = 0.0f32;
            for i in 0..8 {
                s += src[g * 8 + i].abs();
            }
            sub_mean[g] = s * 0.125;
            if sub_mean[g] > max_m { max_m = sub_mean[g]; }
        }
        let d = max_m / 15.0;
        dst[0..2].copy_from_slice(&f16_to_le(d));
        let d_eff = f16_from_le(dst[0], dst[1]);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        for g in 0..32 {
            let sc = round_to_i32(sub_mean[g] * inv_d).clamp(0, 15) as u8;
            dst[34 + (g >> 1)] |= sc << ((g & 1) * 4);
            let mut bits = 0u8;
            for i in 0..8 {
                if src[g * 8 + i] >= 0.0 {
                    bits |= 1u8 << i;
                }
            }
            dst[2 + g] = bits;
        }
    }

    #[inline(never)]
    pub fn decode_block(src: &[u8], dst: &mut [f32]) {
        let d = f16_from_le(src[0], src[1]);
        for g in 0..32 {
            let sc = ((src[34 + (g >> 1)] >> ((g & 1) * 4)) & 0x0F) as f32;
            let mag = d * sc;
            let bits = src[2 + g];
            for i in 0..8 {
                dst[g * 8 + i] = if ((bits >> i) & 1) != 0 { mag } else { -mag };
            }
        }
    }
}

impl_inline_256_codec!(GgufIq1SCodec, QuantScheme::GgufIq1S, 50);

// ============================================================================
// 7. BnbFp4Codec (bitsandbytes FP4 E2M1 AbsMax: 64 elems / 32B + 1x F32 scale)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct BnbFp4Codec;

impl QuantCodecPair for BnbFp4Codec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(QuantScheme::BnbFp4)
    }
    fn block_elements(&self) -> usize { 64 }
    fn block_bytes(&self) -> usize { 32 }
    fn scale_storage_mode(&self) -> ScaleStorageMode { ScaleStorageMode::SplitScaleBuffer }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        req_bytes(QuantScheme::BnbFp4, numel, 64, 32)
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        req_scales(QuantScheme::BnbFp4, numel, 64, 1)
    }
    fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], scale: &mut [f32], _rnd: RoundingMode) -> Result<(), QuantCodecError> {
        let blocks = check_len(QuantScheme::BnbFp4, src.len(), 64, 32, dst.len(), src.len() / 64, scale.len())?;
        for b in 0..blocks {
            let blk = &src[b * 64..(b + 1) * 64];
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            scale[b] = amax;
            let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
            for j in 0..32 {
                let q0 = nearest_lut_idx(blk[2 * j] * inv, &BNB_FP4_LUT) as u8;
                let q1 = nearest_lut_idx(blk[2 * j + 1] * inv, &BNB_FP4_LUT) as u8;
                dst[b * 32 + j] = q0 | (q1 << 4);
            }
        }
        Ok(())
    }
    fn decode_to_f32(&self, src: &[u8], scale: &[f32], dst: &mut [f32]) -> Result<(), QuantCodecError> {
        let blocks = check_len(QuantScheme::BnbFp4, dst.len(), 64, 32, src.len(), dst.len() / 64, scale.len())?;
        for b in 0..blocks {
            let s = scale[b];
            for j in 0..32 {
                let byte = src[b * 32 + j];
                dst[b * 64 + 2 * j] = BNB_FP4_LUT[(byte & 0x0F) as usize] * s;
                dst[b * 64 + 2 * j + 1] = BNB_FP4_LUT[(byte >> 4) as usize] * s;
            }
        }
        Ok(())
    }
    fn dot_f32(&self, q_lhs: &[u8], lhs_scale: &[f32], rhs_f32: &[f32]) -> Result<f32, QuantCodecError> {
        let blocks = check_len(QuantScheme::BnbFp4, rhs_f32.len(), 64, 32, q_lhs.len(), rhs_f32.len() / 64, lhs_scale.len())?;
        let mut acc = 0.0f64;
        for b in 0..blocks {
            let s = lhs_scale[b] as f64;
            for j in 0..32 {
                let byte = q_lhs[b * 32 + j];
                let w0 = BNB_FP4_LUT[(byte & 0x0F) as usize] as f64 * s;
                let w1 = BNB_FP4_LUT[(byte >> 4) as usize] as f64 * s;
                acc += w0 * rhs_f32[b * 64 + 2 * j] as f64 + w1 * rhs_f32[b * 64 + 2 * j + 1] as f64;
            }
        }
        Ok(acc as f32)
    }
}

// ============================================================================
// 8 & 9. HQQ INT4 (64e/32B) & HQQ INT2 (64e/16B)
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct HqqInt4Codec;

impl QuantCodecPair for HqqInt4Codec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(QuantScheme::HqqInt4)
    }
    fn block_elements(&self) -> usize { 64 }
    fn block_bytes(&self) -> usize { 32 }
    fn scale_storage_mode(&self) -> ScaleStorageMode { ScaleStorageMode::SplitScaleBuffer }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        req_bytes(QuantScheme::HqqInt4, numel, 64, 32)
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        req_scales(QuantScheme::HqqInt4, numel, 64, 2)
    }
    fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], scale: &mut [f32], _rnd: RoundingMode) -> Result<(), QuantCodecError> {
        let blocks = check_len(QuantScheme::HqqInt4, src.len(), 64, 32, dst.len(), (src.len() / 64) * 2, scale.len())?;
        for b in 0..blocks {
            let blk = &src[b * 64..(b + 1) * 64];
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for &x in blk {
                if x < vmin { vmin = x; }
                if x > vmax { vmax = x; }
            }
            let s = (vmax - vmin) / 15.0;
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            scale[2 * b] = s;
            scale[2 * b + 1] = vmin;
            for j in 0..32 {
                let q0 = round_to_i32((blk[2 * j] - vmin) * inv).clamp(0, 15) as u8;
                let q1 = round_to_i32((blk[2 * j + 1] - vmin) * inv).clamp(0, 15) as u8;
                dst[b * 32 + j] = q0 | (q1 << 4);
            }
        }
        Ok(())
    }
    fn decode_to_f32(&self, src: &[u8], scale: &[f32], dst: &mut [f32]) -> Result<(), QuantCodecError> {
        let blocks = check_len(QuantScheme::HqqInt4, dst.len(), 64, 32, src.len(), (dst.len() / 64) * 2, scale.len())?;
        for b in 0..blocks {
            let s = scale[2 * b];
            let z = scale[2 * b + 1];
            for j in 0..32 {
                let byte = src[b * 32 + j];
                dst[b * 64 + 2 * j] = (byte & 0x0F) as f32 * s + z;
                dst[b * 64 + 2 * j + 1] = (byte >> 4) as f32 * s + z;
            }
        }
        Ok(())
    }
    fn dot_f32(&self, q_lhs: &[u8], lhs_scale: &[f32], rhs_f32: &[f32]) -> Result<f32, QuantCodecError> {
        let blocks = check_len(QuantScheme::HqqInt4, rhs_f32.len(), 64, 32, q_lhs.len(), (rhs_f32.len() / 64) * 2, lhs_scale.len())?;
        let mut acc = 0.0f64;
        for b in 0..blocks {
            let s = lhs_scale[2 * b] as f64;
            let z = lhs_scale[2 * b + 1] as f64;
            for j in 0..32 {
                let byte = q_lhs[b * 32 + j];
                acc += ((byte & 0x0F) as f64 * s + z) * rhs_f32[b * 64 + 2 * j] as f64;
                acc += ((byte >> 4) as f64 * s + z) * rhs_f32[b * 64 + 2 * j + 1] as f64;
            }
        }
        Ok(acc as f32)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HqqInt2Codec;

impl QuantCodecPair for HqqInt2Codec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(QuantScheme::HqqInt2)
    }
    fn block_elements(&self) -> usize { 64 }
    fn block_bytes(&self) -> usize { 16 }
    fn scale_storage_mode(&self) -> ScaleStorageMode { ScaleStorageMode::SplitScaleBuffer }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        req_bytes(QuantScheme::HqqInt2, numel, 64, 16)
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        req_scales(QuantScheme::HqqInt2, numel, 64, 2)
    }
    fn encode_from_f32(&self, src: &[f32], dst: &mut [u8], scale: &mut [f32], _rnd: RoundingMode) -> Result<(), QuantCodecError> {
        let blocks = check_len(QuantScheme::HqqInt2, src.len(), 64, 16, dst.len(), (src.len() / 64) * 2, scale.len())?;
        for b in 0..blocks {
            let blk = &src[b * 64..(b + 1) * 64];
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for &x in blk {
                if x < vmin { vmin = x; }
                if x > vmax { vmax = x; }
            }
            let s = (vmax - vmin) / 3.0;
            scale[2 * b] = s;
            scale[2 * b + 1] = vmin;
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            for j in 0..16 {
                let mut byte = 0u8;
                for k in 0..4 {
                    let q = round_to_i32((blk[j * 4 + k] - vmin) * inv).clamp(0, 3) as u8;
                    byte |= q << (k * 2);
                }
                dst[b * 16 + j] = byte;
            }
        }
        Ok(())
    }
    fn decode_to_f32(&self, src: &[u8], scale: &[f32], dst: &mut [f32]) -> Result<(), QuantCodecError> {
        let blocks = check_len(QuantScheme::HqqInt2, dst.len(), 64, 16, src.len(), (dst.len() / 64) * 2, scale.len())?;
        for b in 0..blocks {
            let s = scale[2 * b];
            let z = scale[2 * b + 1];
            for j in 0..16 {
                let byte = src[b * 16 + j];
                for k in 0..4 {
                    dst[b * 64 + j * 4 + k] = ((byte >> (k * 2)) & 0x3) as f32 * s + z;
                }
            }
        }
        Ok(())
    }
    fn dot_f32(&self, q_lhs: &[u8], lhs_scale: &[f32], rhs_f32: &[f32]) -> Result<f32, QuantCodecError> {
        let blocks = check_len(QuantScheme::HqqInt2, rhs_f32.len(), 64, 16, q_lhs.len(), (rhs_f32.len() / 64) * 2, lhs_scale.len())?;
        let mut acc = 0.0f64;
        for b in 0..blocks {
            let s = lhs_scale[2 * b] as f64;
            let z = lhs_scale[2 * b + 1] as f64;
            for j in 0..16 {
                let byte = q_lhs[b * 16 + j];
                for k in 0..4 {
                    acc += (((byte >> (k * 2)) & 0x3) as f64 * s + z) * rhs_f32[b * 64 + j * 4 + k] as f64;
                }
            }
        }
        Ok(acc as f32)
    }
}

/// Unscaled PyTorch 2.6+ `float4_e2m1fn_x2` packed FP4 helper (`2 elems / byte`).
pub fn encode_fp4_e2m1_x2(src: &[f32], dst: &mut [u8], rnd: RoundingMode) -> Result<(), QuantCodecError> {
    if src.len() % 2 != 0 {
        return Err(QuantCodecError::UnalignedElementCount {
            scheme: None,
            block_elems: 2,
            actual: src.len(),
        });
    }
    let need = src.len() / 2;
    if dst.len() < need {
        return Err(QuantCodecError::DataBufferLenMismatch {
            expected: need,
            actual: dst.len(),
        });
    }
    for j in 0..need {
        let q0 = (GenericSoftFloatEngine::encode_from_f32(FloatSpec::FP4_E2M1FN, src[2 * j], rnd, (2 * j) as u64)? & 0x0F) as u8;
        let q1 = (GenericSoftFloatEngine::encode_from_f32(FloatSpec::FP4_E2M1FN, src[2 * j + 1], rnd, (2 * j + 1) as u64)? & 0x0F) as u8;
        dst[j] = q0 | (q1 << 4);
    }
    Ok(())
}

/// Unscaled PyTorch 2.6+ `float4_e2m1fn_x2` unpack helper (`2 elems / byte` -> `f32`).
pub fn decode_fp4_e2m1_x2(src: &[u8], dst: &mut [f32]) -> Result<(), QuantCodecError> {
    if dst.len() % 2 != 0 {
        return Err(QuantCodecError::UnalignedElementCount {
            scheme: None,
            block_elems: 2,
            actual: dst.len(),
        });
    }
    let need = dst.len() / 2;
    if src.len() < need {
        return Err(QuantCodecError::DataBufferLenMismatch {
            expected: need,
            actual: src.len(),
        });
    }
    for j in 0..need {
        let b = src[j];
        dst[2 * j] = GenericSoftFloatEngine::decode_to_f32(FloatSpec::FP4_E2M1FN, (b & 0x0F) as u32)?;
        dst[2 * j + 1] = GenericSoftFloatEngine::decode_to_f32(FloatSpec::FP4_E2M1FN, (b >> 4) as u32)?;
    }
    Ok(())
}
