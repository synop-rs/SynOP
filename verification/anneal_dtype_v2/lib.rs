//! Anneal Profile v2 Formal Verification Target (`synop-dtype` unsafe raw-pointer loads & stores).
//!
//! Verifies that raw-pointer dereference & write of:
//! 0. `load_packed_u32_word(p: *const u32) -> u32`    (4B aligned load)
//! 1. `load_bitpacked_u64_word(p: *const u64) -> u64` (8B aligned load, BitPackedWord / 8-lane FP8 SWAR)
//! 2. `store_packed_u32_word(p: *mut u32, v: u32)`    (4B aligned mutable store)
//! 3. `store_bitpacked_u64_word(p: *mut u64, v: u64)` (8B aligned mutable store)
//! are UB-free under explicit alignment, liveness, mutability, in-bounds, and initialization
//! contracts, and satisfy exact Profile v2 memory semantics.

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

/// # Safety
///
/// `p` must point to a live, mutable, 4-byte-aligned, 4-byte-in-bounds allocation.
pub unsafe fn store_packed_u32_word(p: *mut u32, v: u32) {
    unsafe { *p = v; }
}

/// # Safety
///
/// `p` must point to a live, mutable, 8-byte-aligned, 8-byte-in-bounds allocation.
pub unsafe fn store_bitpacked_u64_word(p: *mut u64, v: u64) {
    unsafe { *p = v; }
}
