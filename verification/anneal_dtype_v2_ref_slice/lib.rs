//! Anneal Profile v2 verification target for `synop-dtype` mutable-reference
//! and bounds-checked slice operations.

#![no_std]

/// In-place bit set mirroring `BitPackedWord::with_bit(..., true)`.
#[inline(never)]
pub fn bitpacked_set_bit_in_place(word: &mut u64, bit: u32) -> bool {
    if bit < 64 {
        *word |= 1u64 << bit;
        true
    } else {
        false
    }
}

/// In-place Kernighan lowest-bit clear mirroring `ActiveBitIter::next`.
#[inline(never)]
pub fn bitpacked_clear_lowest_bit_in_place(rem: &mut u64) -> bool {
    let v = *rem;
    if v == 0 {
        false
    } else {
        *rem = v & (v - 1);
        true
    }
}

/// Bounds-checked `u64` word read from a bitpacked slice.
#[inline(never)]
pub fn bitpacked_read_word_checked(words: &[u64], idx: usize) -> u64 {
    if idx < words.len() {
        words[idx]
    } else {
        0
    }
}

/// Bounds-checked FP8 byte read from a byte slice.
#[inline(never)]
pub fn fp8_read_byte_checked(bytes: &[u8], idx: usize) -> u8 {
    if idx < bytes.len() {
        bytes[idx]
    } else {
        0
    }
}
