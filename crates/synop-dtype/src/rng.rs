//! L0 `#![no_std]` Counter-Based PRNG Foundation (`RngDomain`, `Philox4x32` extended primitives,
//! and stateful forkable [`PhiloxRng`]).
//!
//! Eliminates modulo bias (via Lemire's exact rejection-debiased multiply-high), low-precision
//! 24-bit categorical quantization (via full 53-bit `f64` uniform), boundary `ln(0)` hazards
//! (via exact open `(0, 1)` mapping), and cross-subsystem keystream collisions (via [`RngDomain`]
//! cryptographic `PhiloxKey::fold_in` separation).

use crate::softfloat::{Philox4x32, PhiloxKey};

/// Canonical 64-bit domain separation tags folded into [`PhiloxKey`] so distinct subsystems
/// never collide even when given identical user `(seed, counter)` pairs.
pub struct RngDomain;

impl RngDomain {
    pub const WEIGHT_INIT: u64 = 0x5749_4E49_5400_0001;
    pub const DROPOUT: u64 = 0x4452_4F50_4F55_5402;
    pub const DIFFUSION_INIT: u64 = 0x4449_4646_494E_4903;
    pub const DIFFUSION_STEP: u64 = 0x4449_4646_5354_4504;
    pub const DIFFUSION_TIMESTEP: u64 = 0x4449_4646_5449_4D05;
    pub const DLM_CORRUPT: u64 = 0x444C_4D43_4F52_5206;
    pub const DLM_SAMPLE: u64 = 0x444C_4D53_414D_5007;
    pub const DLM_REMASK: u64 = 0x444C_4D52_454D_4108;
    pub const TOKEN_SAMPLE: u64 = 0x544F_4B53_414D_5009;
    pub const SPEC_VERIFY: u64 = 0x5350_4543_5645_520A;
    pub const DATA_SHUFFLE: u64 = 0x4441_5441_5348_550B;
    pub const SKETCH_LINALG: u64 = 0x534B_4554_4348_4C0C;
    pub const TELEMETRY: u64 = 0x5445_4C45_4D45_540D;
}

impl PhiloxKey {
    /// Derives a domain-separated key from `(seed, domain_tag)` using full 10-round Philox mixing.
    #[inline]
    pub const fn from_seed_domain(seed: u64, domain_tag: u64) -> Self {
        Self::from_u64(seed, 0).fold_in(domain_tag)
    }

    /// Derives a domain- and stream-separated key from `(seed, domain_tag, stream_id)`.
    #[inline]
    pub const fn from_seed_domain_stream(seed: u64, domain_tag: u64, stream_id: u64) -> Self {
        Self::from_u64(seed, 0).fold_in(domain_tag).fold_in(stream_id)
    }
}

impl Philox4x32 {
    /// Full 64-bit counter-based random integer (`elem_idx` selects a pair of 32-bit Philox lanes).
    #[inline]
    pub const fn sample_u64(pk: PhiloxKey, elem_idx: u64) -> u64 {
        let block = Self::sample_4(pk, elem_idx >> 1);
        let lo = block[((elem_idx & 1) * 2) as usize] as u64;
        let hi = block[((elem_idx & 1) * 2 + 1) as usize] as u64;
        lo | (hi << 32)
    }

    /// Strict open-interval `(0.0, 1.0)` uniform `f32` (24-bit mantissa centered at half-ULP).
    /// Safe for `ln(u)` (never returns `0.0` or `1.0`).
    #[inline]
    pub fn sample_open01_f32(pk: PhiloxKey, elem_idx: u64) -> f32 {
        let r24 = Self::sample_u32(pk, elem_idx) >> 8;
        ((r24 as f32) + 0.5f32) * (1.0f32 / 16_777_216.0f32)
    }

    /// Full 53-bit IEEE-754 half-open `[0.0, 1.0)` uniform `f64`.
    /// Eliminates 24-bit probability quantization bias in large-vocab categorical sampling.
    #[inline]
    pub fn sample_unit_f64(pk: PhiloxKey, elem_idx: u64) -> f64 {
        let r53 = Self::sample_u64(pk, elem_idx) >> 11;
        (r53 as f64) * (1.0f64 / 9_007_199_254_740_992.0f64)
    }

    /// Full 53-bit IEEE-754 strict open-interval `(0.0, 1.0)` uniform `f64`.
    /// Safe for `ln(u)` in Box-Muller (`±8.6σ` smooth tails) and Gumbel-Max (`-ln(-ln(u))`).
    #[inline]
    pub fn sample_open01_f64(pk: PhiloxKey, elem_idx: u64) -> f64 {
        let r53 = Self::sample_u64(pk, elem_idx) >> 11;
        ((r53 as f64) + 0.5f64) * (1.0f64 / 9_007_199_254_740_992.0f64)
    }

    /// Unbiased Rademacher `{-1.0, +1.0}` sample using the MSB of a 32-bit Philox lane.
    #[inline]
    pub fn sample_rademacher_f64(pk: PhiloxKey, elem_idx: u64) -> f64 {
        if (Self::sample_u32(pk, elem_idx) >> 31) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Unbiased bounded `u32` in `[0, bound)` via Lemire's exact multiply-high rejection method.
    /// Eliminates `% bound` modulo bias completely; returns `0` if `bound <= 1`.
    #[inline]
    pub const fn sample_bounded_u32(pk: PhiloxKey, stream_idx: u64, bound: u32) -> u32 {
        if bound <= 1 {
            return 0;
        }
        // Threshold = (2^32 - bound) % bound = (-bound) % bound
        let threshold = bound.wrapping_neg() % bound;
        let sub_key = pk.fold_in(stream_idx);
        let mut attempt = 0u64;
        loop {
            let x = Self::sample_u32(sub_key, attempt) as u64;
            let m = x.wrapping_mul(bound as u64);
            let lo = m as u32;
            if lo >= threshold {
                return (m >> 32) as u32;
            }
            attempt = attempt.wrapping_add(1);
        }
    }

    /// Unbiased bounded `u64` in `[0, bound)` via Lemire's 128-bit multiply-high rejection method.
    /// Eliminates `% bound` modulo bias completely; returns `0` if `bound <= 1`.
    #[inline]
    pub const fn sample_bounded_u64(pk: PhiloxKey, stream_idx: u64, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let threshold = bound.wrapping_neg() % bound;
        let sub_key = pk.fold_in(stream_idx);
        let mut attempt = 0u64;
        loop {
            let x = Self::sample_u64(sub_key, attempt) as u128;
            let m = x.wrapping_mul(bound as u128);
            let lo = m as u64;
            if lo >= threshold {
                return (m >> 64) as u64;
            }
            attempt = attempt.wrapping_add(1);
        }
    }
}

/// `#![no_std]` stateful counter-based PRNG stream backed by L0 [`Philox4x32`].
///
/// Caches each 4-word Philox block internally (4× fewer cipher evaluations than stateless indexing),
/// supports cryptographic stream forking via [`PhiloxRng::fork`] without inter-stream correlation,
/// and provides unbiased Lemire bounded integers + Fisher-Yates shuffling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhiloxRng {
    key: PhiloxKey,
    block_idx: u64,
    buf: [u32; 4],
    lane: u8,
}

impl PhiloxRng {
    /// Creates a new stream from a concrete [`PhiloxKey`].
    #[inline]
    pub const fn from_key(key: PhiloxKey) -> Self {
        Self {
            key,
            block_idx: 0,
            buf: [0; 4],
            lane: 4, // empty cache -> fills on first draw
        }
    }

    /// Creates a domain-separated stream from `(seed, domain_tag)`.
    #[inline]
    pub const fn from_seed(seed: u64, domain_tag: u64) -> Self {
        Self::from_key(PhiloxKey::from_seed_domain(seed, domain_tag))
    }

    /// Returns the underlying [`PhiloxKey`].
    #[inline]
    pub const fn key(&self) -> PhiloxKey {
        self.key
    }

    /// Forks an independent child stream using full 10-round Philox key folding (`fold_in`).
    #[inline]
    pub const fn fork(&self, sub_tag: u64) -> Self {
        Self::from_key(self.key.fold_in(sub_tag))
    }

    /// Draws the next 32-bit uniform random integer.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.lane >= 4 {
            self.buf = Philox4x32::sample_4(self.key, self.block_idx);
            self.block_idx = self.block_idx.wrapping_add(1);
            self.lane = 0;
        }
        let v = self.buf[self.lane as usize];
        self.lane += 1;
        v
    }

    /// Draws the next 64-bit uniform random integer (2 consecutive Philox words).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = self.next_u32() as u64;
        let hi = self.next_u32() as u64;
        lo | (hi << 32)
    }

    /// Draws a 24-bit half-open `[0.0, 1.0)` `f32`.
    #[inline]
    pub fn next_unit_f32(&mut self) -> f32 {
        let r24 = self.next_u32() >> 8;
        (r24 as f32) * (1.0f32 / 16_777_216.0f32)
    }

    /// Draws a 24-bit strict open `(0.0, 1.0)` `f32`.
    #[inline]
    pub fn next_open01_f32(&mut self) -> f32 {
        let r24 = self.next_u32() >> 8;
        ((r24 as f32) + 0.5f32) * (1.0f32 / 16_777_216.0f32)
    }

    /// Draws a full 53-bit half-open `[0.0, 1.0)` `f64`.
    #[inline]
    pub fn next_unit_f64(&mut self) -> f64 {
        let r53 = self.next_u64() >> 11;
        (r53 as f64) * (1.0f64 / 9_007_199_254_740_992.0f64)
    }

    /// Draws a full 53-bit strict open `(0.0, 1.0)` `f64`.
    #[inline]
    pub fn next_open01_f64(&mut self) -> f64 {
        let r53 = self.next_u64() >> 11;
        ((r53 as f64) + 0.5f64) * (1.0f64 / 9_007_199_254_740_992.0f64)
    }

    /// Draws an unbiased Rademacher `{-1.0, +1.0}` sample.
    #[inline]
    pub fn next_rademacher_f64(&mut self) -> f64 {
        if (self.next_u32() >> 31) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Draws an unbiased `u32` in `[0, bound)` via Lemire's exact rejection method.
    #[inline]
    pub fn next_bounded_u32(&mut self, bound: u32) -> u32 {
        if bound <= 1 {
            return 0;
        }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let x = self.next_u32() as u64;
            let m = x.wrapping_mul(bound as u64);
            if (m as u32) >= threshold {
                return (m >> 32) as u32;
            }
        }
    }

    /// Draws an unbiased `u64` in `[0, bound)` via Lemire's 128-bit rejection method.
    #[inline]
    pub fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let x = self.next_u64() as u128;
            let m = x.wrapping_mul(bound as u128);
            if (m as u64) >= threshold {
                return (m >> 64) as u64;
            }
        }
    }

    /// Unbiased Fisher-Yates in-place shuffle (zero modulo bias).
    #[inline]
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let mut i = slice.len();
        while i > 1 {
            let j = self.next_bounded_u64(i as u64) as usize;
            i -= 1;
            slice.swap(i, j);
        }
    }

    /// Draws a standard normal `N(0, 1)` `f64` via exact open `(0, 1)` Box-Muller transform.
    #[cfg(any(test, feature = "std"))]
    #[inline]
    pub fn next_normal_f64(&mut self) -> f64 {
        let u1 = self.next_open01_f64();
        let u2 = self.next_open01_f64();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }

    /// Draws a standard normal `N(0, 1)` `f32` via exact open `(0, 1)` Box-Muller transform.
    #[cfg(any(test, feature = "std"))]
    #[inline]
    pub fn next_normal_f32(&mut self) -> f32 {
        self.next_normal_f64() as f32
    }

    /// Fills `dst` with independent standard normal `N(0, 1)` `f64` samples using paired Box-Muller.
    #[cfg(any(test, feature = "std"))]
    pub fn fill_normal_f64(&mut self, dst: &mut [f64]) {
        let mut i = 0;
        while i < dst.len() {
            let u1 = self.next_open01_f64();
            let u2 = self.next_open01_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = core::f64::consts::TAU * u2;
            dst[i] = r * theta.cos();
            if i + 1 < dst.len() {
                dst[i + 1] = r * theta.sin();
            }
            i += 2;
        }
    }

    /// Fills `dst` with independent standard normal `N(0, 1)` `f32` samples using paired Box-Muller.
    #[cfg(any(test, feature = "std"))]
    pub fn fill_normal_f32(&mut self, dst: &mut [f32]) {
        let mut i = 0;
        while i < dst.len() {
            let u1 = self.next_open01_f64();
            let u2 = self.next_open01_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = core::f64::consts::TAU * u2;
            dst[i] = (r * theta.cos()) as f32;
            if i + 1 < dst.len() {
                dst[i + 1] = (r * theta.sin()) as f32;
            }
            i += 2;
        }
    }
}

/// Deterministic `#![no_std]` 64-bit FNV-1a hash (canonical L0 SSOT across all SynOP crates).
#[inline]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// Extends an existing FNV-1a-64 hash state with additional bytes.
#[inline]
pub const fn fnv1a_64_update(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}
