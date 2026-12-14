//! Anneal Profile v2 Formal Verification Target (`synop-dtype` unsafe raw-pointer loads).
//!
//! Verifies that raw-pointer dereference of:
//! 0. `load_packed_u32_word(p: *const u32) -> u32` (4-byte aligned, Philox4x32 / 4x FP8 / 8x FP4 word)
//! 1. `load_bitpacked_u64_word(p: *const u64) -> u64` (8-byte aligned, BitPackedWord / 8-lane FP8 SWAR word)
//! is UB-free under explicit alignment, liveness, in-bounds, and initialization contracts,
//! returns the exact little-endian decoded value, and leaves caller memory unchanged.

#![no_std]

/// # Safety
///
/// `p` must point to a live, 4-byte-aligned, 4-byte-in-bounds, fully initialized allocation.
pub unsafe fn load_packed_u32_word(p: *const u32) -> u32 {
    unsafe { *p }
}

/// # Safety
///
/// `p` must point to a live, 8-byte-aligned, 8-byte-in-bounds, fully initialized allocation.
pub unsafe fn load_bitpacked_u64_word(p: *const u64) -> u64 {
    unsafe { *p }
}
