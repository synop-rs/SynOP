//! Anneal Profile v2 Formal Verification Target (`synop-dtype` unsafe raw-pointer load).
//!
//! Verifies that raw-pointer dereference of a packed 32-bit word (`u32`, e.g., Philox4x32 lane /
//! 4x FP8 packed word / 8x FP4 packed word) is UB-free under the explicit 4-byte alignment,
//! liveness, in-bounds, and initialization contract, and returns the exact little-endian value
//! without mutating caller memory.

#![no_std]

/// # Safety
///
/// `p` must point to a live, 4-byte-aligned, 4-byte-in-bounds, fully initialized allocation.
pub unsafe fn load_packed_u32_word(p: *const u32) -> u32 {
    unsafe { *p }
}
