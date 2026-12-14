//! Anneal Profile v1 Expanded Formal Verification Target extracted from `synop-dtype`.
//!
//! Pure pointer-free scalar functions from `crates/synop-dtype/src/{fp8.rs, softfloat.rs, quad_and_element.rs}`:
//! 0. `fp8_swar_has_byte_eq(w: u64, target: u8) -> bool`    (8-lane SWAR byte-eq, `fp8.rs`)
//! 1. `fp8_e4m3fn_swar_has_nan(w: u64) -> bool`             (8-lane SWAR E4M3FN NaN, `fp8.rs`)
//! 2. `fp8_e5m2_swar_has_nan(w: u64) -> bool`               (8-lane SWAR E5M2 NaN, `fp8.rs`)
//! 3. `fp8_e4m3fnuz_swar_has_nan(w: u64) -> bool`           (8-lane SWAR E4M3FNUZ/E5M2FNUZ 0x80 NaN, `fp8.rs`)
//! 4. `fp8_ue8m0_swar_has_nan(w: u64) -> bool`              (8-lane SWAR UE8M0 0xFF NaN, `fp8.rs`)
//! 5. `philox_mulhilo32_hi(a: u32, b: u32) -> u32`          (Philox4x32 Feistel hi-word, `softfloat.rs`)
//! 6. `philox_mulhilo32_lo(a: u32, b: u32) -> u32`          (Philox4x32 Feistel lo-word, `softfloat.rs`)
//! 7. `fp4_e2m1_pack_pair(lo_nib: u8, hi_nib: u8) -> u8`    (NVFP4/MXFP4 2x4-bit packer, `quad_and_element.rs`)
//! 8. `fp4_e2m1_unpack_hi(packed: u8) -> u8`                (NVFP4/MXFP4 hi-nibble unpacker, `quad_and_element.rs`)

#![no_std]

/// Exact scalar translation of `synop-dtype/src/fp8.rs::swar_has_byte_eq`.
pub fn fp8_swar_has_byte_eq(w: u64, target: u8) -> bool {
    let broadcast = (target as u64) * 0x0101_0101_0101_0101u64;
    let x = w ^ broadcast;
    let has_zero = (x - 0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
    has_zero != 0
}

/// 8-lane SWAR NaN detector for FP8 E4M3FN (`(b & 0x7F) > 0x7E`, i.e., `0x7F` or `0xFF`).
pub fn fp8_e4m3fn_swar_has_nan(w: u64) -> bool {
    let mag = w & 0x7F7F_7F7F_7F7F_7F7Fu64;
    let bumped = mag + 0x0101_0101_0101_0101u64;
    (bumped & 0x8080_8080_8080_8080u64) != 0
}

/// 8-lane SWAR NaN detector for FP8 E5M2 (`(b & 0x7F) > 0x7C`, i.e., exp=31, mant!=0).
pub fn fp8_e5m2_swar_has_nan(w: u64) -> bool {
    let mag = w & 0x7F7F_7F7F_7F7F_7F7Fu64;
    let bumped = mag + 0x0303_0303_0303_0303u64;
    (bumped & 0x8080_8080_8080_8080u64) != 0
}

/// 8-lane SWAR NaN detector for FP8 E4M3FNUZ & E5M2FNUZ (negative-zero slot `0x80` = NaN).
pub fn fp8_e4m3fnuz_swar_has_nan(w: u64) -> bool {
    let x = w ^ 0x8080_8080_8080_8080u64;
    let has_zero = (x - 0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
    has_zero != 0
}

/// 8-lane SWAR NaN detector for MXFP/NVFP4 scale factor UE8M0 (`0xFF` = NaN).
pub fn fp8_ue8m0_swar_has_nan(w: u64) -> bool {
    let x = w ^ 0xFFFF_FFFF_FFFF_FFFFu64;
    let has_zero = (x - 0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
    has_zero != 0
}

/// Philox4x32 Feistel hi-32 multiply (`((a as u64) * (b as u64)) >> 32`).
pub fn philox_mulhilo32_hi(a: u32, b: u32) -> u32 {
    (((a as u64) * (b as u64)) >> 32) as u32
}

/// Philox4x32 Feistel lo-32 multiply (`a.wrapping_mul(b)`).
pub fn philox_mulhilo32_lo(a: u32, b: u32) -> u32 {
    a * b
}

/// NVFP4 / MXFP4 2x4-bit nibble packing (`(lo & 0x0F) | ((hi & 0x0F) << 4)`).
pub fn fp4_e2m1_pack_pair(lo_nib: u8, hi_nib: u8) -> u8 {
    (lo_nib & 0x0Fu8) | ((hi_nib & 0x0Fu8) << 4)
}

/// NVFP4 / MXFP4 hi-nibble extraction (`(packed >> 4) & 0x0F`).
pub fn fp4_e2m1_unpack_hi(packed: u8) -> u8 {
    (packed >> 4) & 0x0Fu8
}
