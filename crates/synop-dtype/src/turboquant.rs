//! **TurboQuant** (`TurboQuant_mse` + `TurboQuant_prod` with 1-bit QJL Residual Correction)
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero-`libm`, deterministic `Philox4x32`-seeded
//! online vector & KV-cache quantization implementing Google Research's **TurboQuant** algorithm:
//!
//! 1. **Orthogonal Preconditioning (Randomized Fast Walsh-Hadamard Transform, `O(d log d)`)**:
//!    Applies $y = \frac{1}{\sqrt{d}} H (D x)$ where $D \in \{\pm 1\}^d$ is deterministically
//!    generated from [`Philox4x32`]. This spreads outlier energy uniformly across coordinates so
//!    each coordinate follows a concentrated Beta / Gaussian $\mathcal{N}(0, \|x\|_2^2 / d)$
//!    distribution **without per-block min/max scaling metadata**.
//! 2. **Stage 1 — Optimal Lloyd-Max Scalar Quantizer (`TurboQuant_mse`)**:
//!    Maps each normalized rotated coordinate $y_i / (\|x\|_2 / \sqrt{d})$ to the nearest
//!    information-theoretically optimal $\mathcal{N}(0, 1)$ Lloyd-Max centroid (`2`, `3`, or `4`
//!    bits/dim) with exact bit-packed storage.
//! 3. **Stage 2 — 1-Bit QJL Residual Correction (`TurboQuant_prod`)**:
//!    Quantizes $x$ to $(b - 1)$ MSE bits, forms residual $r = x - \hat{x}_{\text{mse}}$, and
//!    stores $\|r\|_2$ plus a 1-bit Quantized Johnson-Lindenstrauss sign sketch
//!    $z = \operatorname{sign}(S r) \in \{\pm 1\}^d$ (packed `d/8` bytes) yielding a
//!    mathematically **unbiased inner-product estimator**:
//!    $$\widehat{\langle q, k \rangle} = \langle q, \hat{k}_{\text{mse}} \rangle + \sqrt{\frac{\pi}{2}} \frac{\|r\|_2}{d} \langle S q, z \rangle.$$

use crate::softfloat::Philox4x32;

/// Supported per-coordinate bit-widths for TurboQuant (`2`, `3`, or `4` bits/dim).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TurboQuantBits {
    Bits2 = 2,
    Bits3 = 3,
    Bits4 = 4,
}

impl TurboQuantBits {
    #[inline]
    pub const fn bits(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn levels(self) -> usize {
        1usize << (self as usize)
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            2 => Some(Self::Bits2),
            3 => Some(Self::Bits3),
            4 => Some(Self::Bits4),
            _ => None,
        }
    }

    /// Optimal standard-normal $\mathcal{N}(0, 1)$ Lloyd-Max scalar centroids (Max, 1960).
    #[inline]
    pub const fn centroids(self) -> &'static [f32] {
        match self {
            Self::Bits2 => &LLOYD_MAX_2BIT,
            Self::Bits3 => &LLOYD_MAX_3BIT,
            Self::Bits4 => &LLOYD_MAX_4BIT,
        }
    }

    /// Packed payload byte count for `dim` coordinates (excluding the 4B scalar norm).
    #[inline]
    pub const fn packed_index_bytes(self, dim: usize) -> usize {
        (dim * self.bits()).div_ceil(8)
    }
}

/// Exact 2-bit (4-level) Lloyd-Max centroids for $\mathcal{N}(0, 1)$ (MSE = 0.1175).
pub const LLOYD_MAX_2BIT: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];

/// Exact 3-bit (8-level) Lloyd-Max centroids for $\mathcal{N}(0, 1)$ (MSE = 0.03454).
pub const LLOYD_MAX_3BIT: [f32; 8] = [
    -2.1519928, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519928,
];

/// Exact 4-bit (16-level) Lloyd-Max centroids for $\mathcal{N}(0, 1)$ (MSE = 0.009497).
pub const LLOYD_MAX_4BIT: [f32; 16] = [
    -2.7326207, -2.0690172, -1.6180476, -1.2561578, -0.9423438, -0.6567576, -0.3880494, -0.1283992,
    0.1283992, 0.3880494, 0.6567576, 0.9423438, 1.2561578, 1.6180476, 2.0690172, 2.7326207,
];

/// $\sqrt{\pi / 2} \approx 1.2533141373$ unbiased QJL scaling constant.
pub const SQRT_PI_OVER_2: f64 = 1.253_314_137_315_500_3;

/// Error returned by TurboQuant codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurboQuantError {
    /// Vector dimension must be a non-zero power of two (e.g., 32, 64, 128, 256) for exact FWHT.
    DimNotPowerOfTwo,
    /// Output or input buffer length mismatch.
    BufferLengthMismatch,
    /// `TurboQuant_prod` requires total `bits >= 3` (at least 2 MSE bits + 1 QJL sign bit).
    ProdRequiresAtLeast3Bits,
    /// Input contains non-finite (`NaN` / `±Inf`) values.
    NonFiniteInput,
}

/// Zero-`libm` pure-Rust Newton-Raphson square root for `f64` (exact to IEEE-754 ulp).
#[inline]
pub fn sqrt_f64_no_libm(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    // Fast initial guess via IEEE-754 exponent halving.
    let bits = x.to_bits();
    let mut y = f64::from_bits(((bits >> 1) + (1023u64 << 51)).max(1));
    for _ in 0..8 {
        y = 0.5 * (y + x / y);
    }
    y
}

#[inline]
fn validate_pow2_finite(x: &[f32]) -> Result<(), TurboQuantError> {
    if x.is_empty() || !x.len().is_power_of_two() {
        return Err(TurboQuantError::DimNotPowerOfTwo);
    }
    for &v in x {
        if !v.is_finite() {
            return Err(TurboQuantError::NonFiniteInput);
        }
    }
    Ok(())
}

/// Deterministic Rademacher sign (`+1.0` or `-1.0`) for coordinate `idx` from `Philox4x32`.
#[inline]
fn philox_rademacher_sign(seed: u64, tag: u32, idx: usize) -> f32 {
    let key = [seed as u32, (seed >> 32) as u32];
    let block = (idx >> 5) as u32;
    let bit = (idx & 31) as u32;
    let words = Philox4x32::eval_10(key, [block, tag, 0x5451_5248, 0]);
    if ((words[0] >> bit) & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Deterministic approximate standard-normal $\mathcal{N}(0, 1)$ sample using Irwin-Hall sum of
/// 12 uniform `[0, 1)` Philox words (exact mean `0`, variance `1`, zero `libm`!).
#[inline]
fn philox_std_normal(seed: u64, row: usize, col: usize) -> f32 {
    let s = seed ^ 0x514A_4C5F_5052_4F4A;
    let key = [s as u32, (s >> 32) as u32];
    let mut sum = 0.0f64;
    for k in 0..3u32 {
        let w = Philox4x32::eval_10(key, [row as u32, col as u32, k, 0x514A_4C00]);
        const INV_2_32: f64 = 1.0 / 4294967296.0;
        sum += (w[0] as f64) * INV_2_32;
        sum += (w[1] as f64) * INV_2_32;
        sum += (w[2] as f64) * INV_2_32;
        sum += (w[3] as f64) * INV_2_32;
    }
    (sum - 6.0) as f32
}

/// In-place unnormalized Fast Walsh-Hadamard Transform (`O(d log d)`).
fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let u = buf[j];
                let v = buf[j + h];
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
}

/// Forward Randomized Fast Walsh-Hadamard Orthogonal Rotation:
/// $y = \frac{1}{\sqrt{d}} H (D_2 \cdot \frac{1}{\sqrt{d}} H (D_1 x))$ (2-round RHT for stronger
/// coordinate Gaussianity and near-zero coherence across arbitrary structured KV vectors).
pub fn rht_forward_inplace(buf: &mut [f32], seed: u64) -> Result<(), TurboQuantError> {
    validate_pow2_finite(buf)?;
    let d = buf.len();
    let inv_sqrt_d = (1.0 / sqrt_f64_no_libm(d as f64)) as f32;
    for round in 0..2u32 {
        for (i, v) in buf.iter_mut().enumerate() {
            *v *= philox_rademacher_sign(seed, round, i);
        }
        fwht_inplace(buf);
        for v in buf.iter_mut() {
            *v *= inv_sqrt_d;
        }
    }
    Ok(())
}

/// Exact inverse of [`rht_forward_inplace`] ($R^\top = R^{-1}$):
/// preserves $\|x\|_2$ and inner products to floating-point precision (`< 1e-6`).
pub fn rht_inverse_inplace(buf: &mut [f32], seed: u64) -> Result<(), TurboQuantError> {
    validate_pow2_finite(buf)?;
    let d = buf.len();
    let inv_sqrt_d = (1.0 / sqrt_f64_no_libm(d as f64)) as f32;
    for round in (0..2u32).rev() {
        fwht_inplace(buf);
        for (i, v) in buf.iter_mut().enumerate() {
            *v *= inv_sqrt_d * philox_rademacher_sign(seed, round, i);
        }
    }
    Ok(())
}

/// Bit-packs `dim` indices (each `< 2^bits`) into `out_packed`.
fn pack_indices(indices: &[u8], bits: TurboQuantBits, out_packed: &mut [u8]) {
    for b in out_packed.iter_mut() {
        *b = 0;
    }
    let bw = bits.bits();
    let mask = ((1u32 << bw) - 1) as u8;
    let mut bit_pos = 0usize;
    for &idx in indices {
        let v = idx & mask;
        for b in 0..bw {
            if ((v >> b) & 1) != 0 {
                let p = bit_pos + b;
                out_packed[p >> 3] |= 1u8 << (p & 7);
            }
        }
        bit_pos += bw;
    }
}

/// Unpacks `dim` indices from `packed` into `out_indices`.
fn unpack_indices(packed: &[u8], bits: TurboQuantBits, out_indices: &mut [u8]) {
    let bw = bits.bits();
    let mut bit_pos = 0usize;
    for dst in out_indices.iter_mut() {
        let mut v = 0u8;
        for b in 0..bw {
            let p = bit_pos + b;
            if ((packed[p >> 3] >> (p & 7)) & 1) != 0 {
                v |= 1u8 << b;
            }
        }
        *dst = v;
        bit_pos += bw;
    }
}

#[inline]
fn nearest_centroid(val: f32, centroids: &[f32]) -> u8 {
    let mut best_idx = 0usize;
    let mut best_dist = (val - centroids[0]).abs();
    let mut i = 1usize;
    while i < centroids.len() {
        let dist = (val - centroids[i]).abs();
        if dist < best_dist {
            best_dist = dist;
            best_idx = i;
        }
        i += 1;
    }
    best_idx as u8
}

/// Stage-1 **TurboQuant_mse** quantization (zero-allocation `#![no_std]` core):
/// - `x`: input vector of power-of-two length `d`
/// - `scratch_rot`: caller-provided scratch slice of length `d`
/// - `scratch_idx`: caller-provided scratch slice of length `d`
/// - `out_packed`: packed indices slice of length `bits.packed_index_bytes(d)`
///
/// Returns the single scalar vector L2 norm $\|x\|_2$ (zero per-block metadata!).
pub fn quantize_mse_into(
    x: &[f32],
    bits: TurboQuantBits,
    seed: u64,
    scratch_rot: &mut [f32],
    scratch_idx: &mut [u8],
    out_packed: &mut [u8],
) -> Result<f32, TurboQuantError> {
    validate_pow2_finite(x)?;
    let d = x.len();
    if scratch_rot.len() != d
        || scratch_idx.len() != d
        || out_packed.len() != bits.packed_index_bytes(d)
    {
        return Err(TurboQuantError::BufferLengthMismatch);
    }
    let mut norm_sq = 0.0f64;
    for (dst, &v) in scratch_rot.iter_mut().zip(x.iter()) {
        *dst = v;
        norm_sq += (v as f64) * (v as f64);
    }
    let norm = sqrt_f64_no_libm(norm_sq) as f32;
    if norm == 0.0 {
        for b in out_packed.iter_mut() {
            *b = 0;
        }
        return Ok(0.0);
    }
    rht_forward_inplace(scratch_rot, seed)?;
    // Rotated coordinates have std = norm / sqrt(d).
    let coord_std = (norm as f64) / sqrt_f64_no_libm(d as f64);
    let inv_std = (1.0 / coord_std) as f32;
    let centroids = bits.centroids();
    for (idx_out, &yv) in scratch_idx.iter_mut().zip(scratch_rot.iter()) {
        *idx_out = nearest_centroid(yv * inv_std, centroids);
    }
    pack_indices(scratch_idx, bits, out_packed);
    Ok(norm)
}

/// Stage-1 **TurboQuant_mse** dequantization (zero-allocation `#![no_std]` core).
pub fn dequantize_mse_into(
    packed: &[u8],
    norm: f32,
    bits: TurboQuantBits,
    seed: u64,
    scratch_idx: &mut [u8],
    out_x: &mut [f32],
) -> Result<(), TurboQuantError> {
    let d = out_x.len();
    if d == 0 || !d.is_power_of_two() {
        return Err(TurboQuantError::DimNotPowerOfTwo);
    }
    if scratch_idx.len() != d || packed.len() != bits.packed_index_bytes(d) {
        return Err(TurboQuantError::BufferLengthMismatch);
    }
    if norm == 0.0 {
        for v in out_x.iter_mut() {
            *v = 0.0;
        }
        return Ok(());
    }
    unpack_indices(packed, bits, scratch_idx);
    let coord_std = ((norm as f64) / sqrt_f64_no_libm(d as f64)) as f32;
    let centroids = bits.centroids();
    for (dst, &idx) in out_x.iter_mut().zip(scratch_idx.iter()) {
        *dst = centroids[idx as usize] * coord_std;
    }
    rht_inverse_inplace(out_x, seed)?;
    Ok(())
}

/// Computes the 1-bit QJL sign sketch $z = \operatorname{sign}(S r) \in \{\pm 1\}^d$ packed into
/// `d / 8` bytes, returning the residual L2 norm $\|r\|_2$.
pub fn qjl_sketch_residual_into(
    residual: &[f32],
    seed: u64,
    out_sign_bits: &mut [u8],
) -> Result<f32, TurboQuantError> {
    validate_pow2_finite(residual)?;
    let d = residual.len();
    if out_sign_bits.len() != d.div_ceil(8) {
        return Err(TurboQuantError::BufferLengthMismatch);
    }
    let mut rnorm_sq = 0.0f64;
    for &v in residual {
        rnorm_sq += (v as f64) * (v as f64);
    }
    let rnorm = sqrt_f64_no_libm(rnorm_sq) as f32;
    for b in out_sign_bits.iter_mut() {
        *b = 0;
    }
    if rnorm == 0.0 {
        return Ok(0.0);
    }
    for row in 0..d {
        let mut dot = 0.0f64;
        for (col, &rv) in residual.iter().enumerate() {
            dot += (philox_std_normal(seed, row, col) as f64) * (rv as f64);
        }
        if dot >= 0.0 {
            out_sign_bits[row >> 3] |= 1u8 << (row & 7);
        }
    }
    Ok(rnorm)
}

/// Evaluates the **unbiased QJL residual inner-product correction**:
/// $$\Delta = \sqrt{\frac{\pi}{2}} \frac{\|r\|_2}{d} \sum_{i=0}^{d-1} (S q)_i \, z_i$$
/// where $z_i \in \{-1, +1\}$ is unpacked from `sign_bits`.
pub fn qjl_residual_inner_product(
    q: &[f32],
    residual_norm: f32,
    sign_bits: &[u8],
    seed: u64,
) -> Result<f32, TurboQuantError> {
    validate_pow2_finite(q)?;
    let d = q.len();
    if sign_bits.len() != d.div_ceil(8) {
        return Err(TurboQuantError::BufferLengthMismatch);
    }
    if residual_norm == 0.0 {
        return Ok(0.0);
    }
    let mut acc = 0.0f64;
    for row in 0..d {
        let mut sq_i = 0.0f64;
        for (col, &qv) in q.iter().enumerate() {
            sq_i += (philox_std_normal(seed, row, col) as f64) * (qv as f64);
        }
        let z_i = if ((sign_bits[row >> 3] >> (row & 7)) & 1) != 0 {
            1.0f64
        } else {
            -1.0f64
        };
        acc += sq_i * z_i;
    }
    Ok((SQRT_PI_OVER_2 * (residual_norm as f64) * acc / (d as f64)) as f32)
}

/// High-level owning `TurboQuantVector` & `TurboQuantCodec` (`std` feature).
#[cfg(any(test, feature = "std"))]
pub mod owned {
    use std::vec;
    use std::vec::Vec;

    use super::{
        dequantize_mse_into, qjl_residual_inner_product, qjl_sketch_residual_into,
        quantize_mse_into, TurboQuantBits, TurboQuantError,
    };

    /// Compact bit-packed TurboQuant vector (`TurboQuant_mse` or `TurboQuant_prod`).
    #[derive(Debug, Clone, PartialEq)]
    pub struct TurboQuantVector {
        pub dim: usize,
        pub mse_bits: TurboQuantBits,
        pub seed: u64,
        pub vector_norm: f32,
        pub mse_packed: Vec<u8>,
        /// Present when encoded with Stage-2 **TurboQuant_prod** (`+1` bit/dim QJL sign sketch).
        pub qjl_residual_norm: Option<f32>,
        pub qjl_sign_bits: Option<Vec<u8>>,
    }

    impl TurboQuantVector {
        /// Total encoded payload bytes (indices + optional QJL bits + scalar norm(s)).
        pub fn encoded_bytes(&self) -> usize {
            let base = self.mse_packed.len() + 4; // 4B vector_norm
            match &self.qjl_sign_bits {
                Some(z) => base + z.len() + 4, // + 1-bit/dim sketch + 4B residual_norm
                None => base,
            }
        }

        /// Effective total bits per coordinate (including scalar norms).
        pub fn effective_bits_per_dim(&self) -> f32 {
            (self.encoded_bytes() * 8) as f32 / (self.dim as f32)
        }

        /// Compression ratio compared to FP16 (`2 * dim` bytes).
        pub fn compression_ratio_vs_fp16(&self) -> f32 {
            (self.dim * 2) as f32 / (self.encoded_bytes() as f32)
        }
    }

    /// Stateful TurboQuant encoder/decoder configured with bit-width and deterministic Philox seed.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct TurboQuantCodec {
        pub total_bits: TurboQuantBits,
        pub seed: u64,
    }

    impl TurboQuantCodec {
        pub const fn new(total_bits: TurboQuantBits, seed: u64) -> Self {
            Self { total_bits, seed }
        }

        /// Encodes `x` using Stage-1 **TurboQuant_mse** (`total_bits` bits/dim).
        pub fn encode_mse(&self, x: &[f32]) -> Result<TurboQuantVector, TurboQuantError> {
            let d = x.len();
            let mut scratch_rot = vec![0.0f32; d];
            let mut scratch_idx = vec![0u8; d];
            let mut packed = vec![0u8; self.total_bits.packed_index_bytes(d)];
            let norm = quantize_mse_into(
                x,
                self.total_bits,
                self.seed,
                &mut scratch_rot,
                &mut scratch_idx,
                &mut packed,
            )?;
            Ok(TurboQuantVector {
                dim: d,
                mse_bits: self.total_bits,
                seed: self.seed,
                vector_norm: norm,
                mse_packed: packed,
                qjl_residual_norm: None,
                qjl_sign_bits: None,
            })
        }

        /// Decodes the Stage-1 MSE reconstruction $\hat{x}_{\text{mse}}$.
        pub fn decode_mse(&self, qv: &TurboQuantVector) -> Result<Vec<f32>, TurboQuantError> {
            let mut scratch_idx = vec![0u8; qv.dim];
            let mut out = vec![0.0f32; qv.dim];
            dequantize_mse_into(
                &qv.mse_packed,
                qv.vector_norm,
                qv.mse_bits,
                qv.seed,
                &mut scratch_idx,
                &mut out,
            )?;
            Ok(out)
        }

        /// Encodes `x` using 2-stage **TurboQuant_prod**:
        /// `(total_bits - 1)` bits MSE stage + `1` bit QJL residual sign sketch (requires `total_bits >= 3`).
        pub fn encode_prod(&self, x: &[f32]) -> Result<TurboQuantVector, TurboQuantError> {
            let mse_bits = match self.total_bits {
                TurboQuantBits::Bits2 => return Err(TurboQuantError::ProdRequiresAtLeast3Bits),
                TurboQuantBits::Bits3 => TurboQuantBits::Bits2,
                TurboQuantBits::Bits4 => TurboQuantBits::Bits3,
            };
            let d = x.len();
            let mut scratch_rot = vec![0.0f32; d];
            let mut scratch_idx = vec![0u8; d];
            let mut packed = vec![0u8; mse_bits.packed_index_bytes(d)];
            let norm = quantize_mse_into(
                x,
                mse_bits,
                self.seed,
                &mut scratch_rot,
                &mut scratch_idx,
                &mut packed,
            )?;
            let mut x_hat = vec![0.0f32; d];
            dequantize_mse_into(&packed, norm, mse_bits, self.seed, &mut scratch_idx, &mut x_hat)?;
            let mut residual = vec![0.0f32; d];
            for i in 0..d {
                residual[i] = x[i] - x_hat[i];
            }
            let mut sign_bits = vec![0u8; d.div_ceil(8)];
            let rnorm = qjl_sketch_residual_into(&residual, self.seed, &mut sign_bits)?;
            Ok(TurboQuantVector {
                dim: d,
                mse_bits,
                seed: self.seed,
                vector_norm: norm,
                mse_packed: packed,
                qjl_residual_norm: Some(rnorm),
                qjl_sign_bits: Some(sign_bits),
            })
        }

        /// Computes unbiased inner product $\widehat{\langle q, k \rangle}$ against a `TurboQuantVector`.
        pub fn inner_product(&self, q: &[f32], k_quant: &TurboQuantVector) -> Result<f32, TurboQuantError> {
            let k_hat = self.decode_mse(k_quant)?;
            let mut base = 0.0f64;
            for (&qi, &ki) in q.iter().zip(k_hat.iter()) {
                base += (qi as f64) * (ki as f64);
            }
            let corr = match (k_quant.qjl_residual_norm, &k_quant.qjl_sign_bits) {
                (Some(rn), Some(sb)) => qjl_residual_inner_product(q, rn, sb, k_quant.seed)? as f64,
                _ => 0.0,
            };
            Ok((base + corr) as f32)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::owned::TurboQuantCodec;
    use super::*;
    use std::vec::Vec;

    #[test]
    fn rht_orthogonal_roundtrip_and_inner_product_preservation() {
        let d = 128usize;
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.17).sin() * 2.5 + if i == 3 { 18.0 } else { 0.0 }).collect();
        let y: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.23).cos() * 1.3).collect();
        let orig_dot: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();

        let mut rx = x.clone();
        let mut ry = y.clone();
        rht_forward_inplace(&mut rx, 0x5451_0001).unwrap();
        rht_forward_inplace(&mut ry, 0x5451_0001).unwrap();
        let rot_dot: f32 = rx.iter().zip(ry.iter()).map(|(a, b)| a * b).sum();
        assert!((orig_dot - rot_dot).abs() < 1e-4, "RHT must preserve inner product");

        // Outlier energy at index 3 (18.0+, peak ~19.2) must be spread out by >2x!
        let max_orig = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_rot = rx.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_rot < max_orig * 0.5, "RHT failed to spread outlier: max_orig={max_orig}, max_rot={max_rot}");

        rht_inverse_inplace(&mut rx, 0x5451_0001).unwrap();
        let max_err = x.iter().zip(rx.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "RHT inverse mismatch: {max_err}");
    }

    #[test]
    fn turboquant_mse_compression_and_accuracy_across_2_3_4_bits() {
        let d = 128usize;
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.13).sin() + if i == 7 { 12.0 } else { 0.0 }).collect();
        let norm_sq: f32 = x.iter().map(|v| v * v).sum();

        let mut prev_rel_mse = f32::INFINITY;
        for bits in [TurboQuantBits::Bits2, TurboQuantBits::Bits3, TurboQuantBits::Bits4] {
            let codec = TurboQuantCodec::new(bits, 42);
            let qv = codec.encode_mse(&x).unwrap();
            let x_hat = codec.decode_mse(&qv).unwrap();
            let err_sq: f32 = x.iter().zip(x_hat.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
            let rel_mse = err_sq / norm_sq;
            assert!(rel_mse < prev_rel_mse, "Higher bits must strictly improve MSE");
            prev_rel_mse = rel_mse;
        }
        // 4-bit TurboQuant MSE on d=128 with massive outlier must stay < 2% relative MSE!
        assert!(prev_rel_mse < 0.02, "4-bit relative MSE too high: {prev_rel_mse}");
        let qv3 = TurboQuantCodec::new(TurboQuantBits::Bits3, 42).encode_mse(&x).unwrap();
        assert!(qv3.compression_ratio_vs_fp16() > 4.5, "3-bit must achieve >4.5x vs FP16");
    }

    #[test]
    fn turboquant_prod_qjl_unbiased_inner_product() {
        let d = 128usize;
        let q: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.11).sin() * 0.8).collect();
        let k: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.19).cos() * 1.1 + if i == 5 { 9.0 } else { 0.0 }).collect();
        let exact_dot: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();

        // Average across 64 independent seeds to verify unbiasedness of 4-bit TurboQuant_prod (3b MSE + 1b QJL)
        let trials = 64usize;
        let mut mean_est = 0.0f64;
        for s in 0..trials {
            let codec = TurboQuantCodec::new(TurboQuantBits::Bits4, 1000 + s as u64);
            let kq = codec.encode_prod(&k).unwrap();
            let est = codec.inner_product(&q, &kq).unwrap();
            mean_est += est as f64;
        }
        mean_est /= trials as f64;
        let rel_bias = ((mean_est - exact_dot as f64).abs()) / (exact_dot.abs() as f64).max(1.0);
        assert!(rel_bias < 0.04, "TurboQuant_prod QJL inner product bias too large: est={mean_est}, exact={exact_dot}");
    }
}
