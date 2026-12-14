//! Anneal Profile v2 verification target for `synop-dtype` mutable-slice
//! bounds-checked writes and `unsafe` indexed raw-pointer offset load/store.

#![no_std]

/// Bounds-checked `u64` word write into a mutable bitpacked slice.
#[inline(never)]
pub fn bitpacked_write_word_checked(words: &mut [u64], idx: usize, val: u64) -> bool {
    if idx < words.len() {
        words[idx] = val;
        true
    } else {
        false
    }
}

/// Bounds-checked FP8 byte write into a mutable byte slice.
#[inline(never)]
pub fn fp8_write_byte_checked(bytes: &mut [u8], idx: usize, val: u8) -> bool {
    if idx < bytes.len() {
        bytes[idx] = val;
        true
    } else {
        false
    }
}

/// Indexed raw-pointer load (`*p.add(idx)`) for bitpacked `u64` word buffers.
///
/// # Safety
/// `p.add(idx)` must lie within a live, initialized, 8-byte aligned allocation.
#[inline(never)]
pub unsafe fn load_bitpacked_u64_at(p: *const u64, idx: usize) -> u64 {
    unsafe { *p.add(idx) }
}

/// Indexed raw-pointer store (`*p.add(idx) = val`) for bitpacked `u64` word buffers.
///
/// # Safety
/// `p.add(idx)` must lie within a live, mutable, 8-byte aligned allocation.
#[inline(never)]
pub unsafe fn store_bitpacked_u64_at(p: *mut u64, idx: usize, val: u64) {
    unsafe {
        *p.add(idx) = val;
    }
}
