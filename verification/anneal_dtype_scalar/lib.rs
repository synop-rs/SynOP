//! Anneal Profile v1 Expanded Formal Verification Target extracted from `synop-dtype`.
//!
//! 15 pure pointer-free scalar functions from `crates/synop-dtype/src/{fp8.rs, softfloat.rs, quad_and_element.rs, scalar.rs, bitpacked.rs}`:
//!  0. `fp8_swar_has_byte_eq(w: u64, target: u8) -> bool`
//!  1. `fp8_e4m3fn_swar_has_nan(w: u64) -> bool`
//!  2. `fp8_e5m2_swar_has_nan(w: u64) -> bool`
//!  3. `fp8_e4m3fnuz_swar_has_nan(w: u64) -> bool`
//!  4. `fp8_ue8m0_swar_has_nan(w: u64) -> bool`
//!  5. `philox_mulhilo32_hi(a: u32, b: u32) -> u32`
//!  6. `philox_mulhilo32_lo(a: u32, b: u32) -> u32`
//!  7. `fp4_e2m1_pack_pair(lo_nib: u8, hi_nib: u8) -> u8`
//!  8. `fp4_e2m1_unpack_hi(packed: u8) -> u8`
//!  9. `fp4_e2m1_unpack_lo(packed: u8) -> u8`
//! 10. `bf16_to_f32_bits(bf16: u16) -> u32`
//! 11. `f32_to_bf16_rne_bits(f32_bits: u32) -> u16`
//! 12. `bitpacked_apply_tail_mask(word: u64, mask: u64) -> u64`
//! 13. `fp8_abs_bits(bits: u8) -> u8`
//! 14. `fp8_neg_bits(bits: u8) -> u8`

#![no_std]

pub fn fp8_swar_has_byte_eq(w: u64, target: u8) -> bool {
    let broadcast = (target as u64) * 0x0101_0101_0101_0101u64;
    let x = w ^ broadcast;
    let has_zero = (x - 0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
    has_zero != 0
}

pub fn fp8_e4m3fn_swar_has_nan(w: u64) -> bool {
    let mag = w & 0x7F7F_7F7F_7F7F_7F7Fu64;
    let bumped = mag + 0x0101_0101_0101_0101u64;
    (bumped & 0x8080_8080_8080_8080u64) != 0
}

pub fn fp8_e5m2_swar_has_nan(w: u64) -> bool {
    let mag = w & 0x7F7F_7F7F_7F7F_7F7Fu64;
    let bumped = mag + 0x0303_0303_0303_0303u64;
    (bumped & 0x8080_8080_8080_8080u64) != 0
}

pub fn fp8_e4m3fnuz_swar_has_nan(w: u64) -> bool {
    let x = w ^ 0x8080_8080_8080_8080u64;
    let has_zero = (x - 0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
    has_zero != 0
}

pub fn fp8_ue8m0_swar_has_nan(w: u64) -> bool {
    let x = w ^ 0xFFFF_FFFF_FFFF_FFFFu64;
    let has_zero = (x - 0x0101_0101_0101_0101u64) & !x & 0x8080_8080_8080_8080u64;
    has_zero != 0
}

pub fn philox_mulhilo32_hi(a: u32, b: u32) -> u32 {
    (((a as u64) * (b as u64)) >> 32) as u32
}

pub fn philox_mulhilo32_lo(a: u32, b: u32) -> u32 {
    a * b
}

pub fn fp4_e2m1_pack_pair(lo_nib: u8, hi_nib: u8) -> u8 {
    (lo_nib & 0x0Fu8) | ((hi_nib & 0x0Fu8) << 4)
}

pub fn fp4_e2m1_unpack_hi(packed: u8) -> u8 {
    (packed >> 4) & 0x0Fu8
}

pub fn fp4_e2m1_unpack_lo(packed: u8) -> u8 {
    packed & 0x0Fu8
}

/// Exact BF16 -> F32 bit widening (`(bf16 as u32) << 16`, `scalar.rs`).
pub fn bf16_to_f32_bits(bf16: u16) -> u32 {
    (bf16 as u32) << 16
}

/// Branchless IEEE-754 Round-to-Nearest-Even (RNE) F32 -> BF16 bit quantization (`scalar.rs`).
pub fn f32_to_bf16_rne_bits(f32_bits: u32) -> u16 {
    let lsb = (f32_bits >> 16) & 1u32;
    let bias = 0x7FFFu32 + lsb;
    ((f32_bits + bias) >> 16) as u16
}

/// Tail-masking step for `BitPackedSliceCodec::count_active_spikes` (`bitpacked.rs`).
pub fn bitpacked_apply_tail_mask(word: u64, mask: u64) -> u64 {
    word & mask
}

/// Branchless FP8 magnitude extraction (`bits & 0x7F`, `fp8.rs`).
pub fn fp8_abs_bits(bits: u8) -> u8 {
    bits & 0x7Fu8
}

/// Branchless FP8 sign negation (`bits ^ 0x80`, `fp8.rs`).
pub fn fp8_neg_bits(bits: u8) -> u8 {
    bits ^ 0x80u8
}
