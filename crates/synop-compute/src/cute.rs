//! Native Zero-Dependency CUTLASS 3.x CuTe Layout, Swizzle, and Collective Mainloop Algebra.
//!
//! Provides mathematically exact CuTe primitives for multi-hardware tiled GEMM and SubCubic-LLM
//! Strassen-Winograd quadrant views without any external dependencies:
//! - [`CuteLayout`]: flat/hierarchical `(shape, stride)` coordinate algebra with CuTe col-major
//!   logical linearization, `coalesce`, `complement`, `composition`, `logical_divide`, and
//!   zero-copy 2×2 quadrant descriptors ([`CuteQuadrantSlice`]).
//! - [`SwizzleAtom`]: exact involutive XOR bank-conflict-free SMEM swizzle (`apply(apply(x)) == x`).
//! - [`TiledMmaAtom`] & [`MainloopSchedule`]: hardware-generation-exact collective mainloop routing
//!   across Ampere (`SM80/86`), Ada (`SM89`), Hopper (`SM90`), Blackwell Datacenter (`SM100`),
//!   Blackwell Workstation (`SM120`), and multi-core AVX2+FMA CPU.

use synop_hal::{GpuArchFamily, GpuArchProfile};

use crate::tensor::{ComputeError, ComputeResult};

/// Quadrant identifier for 2×2 Strassen-Winograd block partitioning.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuadrantId {
    Q00 = 0,
    Q01 = 1,
    Q10 = 2,
    Q11 = 3,
}

/// Zero-copy 2×2 quadrant coordinate descriptor over a row-major parent matrix `[M, N]`.
///
/// Handles both even and odd parent dimensions via exact padded half-extents
/// (`padded_rows = ceil(M / 2)`, `padded_cols = ceil(N / 2)`). Out-of-bounds local coordinates
/// within `[rows..padded_rows)` or `[cols..padded_cols)` logically represent zero-padding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CuteQuadrantSlice {
    pub id: QuadrantId,
    pub row_offset: usize,
    pub col_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub padded_cols: usize,
    pub parent_rows: usize,
    pub parent_cols: usize,
    pub layout: CuteLayout,
}

impl CuteQuadrantSlice {
    /// Linear base element offset of local `(0, 0)` inside the row-major parent buffer.
    #[inline]
    pub const fn base_offset(&self) -> usize {
        self.row_offset * self.parent_cols + self.col_offset
    }

    /// Maps a local padded quadrant coordinate `(local_r, local_c)` into the parent row-major
    /// element offset, returning `None` when the coordinate lies in the logical zero-padding zone.
    #[inline]
    pub const fn parent_offset(&self, local_r: usize, local_c: usize) -> Option<usize> {
        if local_r < self.rows && local_c < self.cols {
            Some((self.row_offset + local_r) * self.parent_cols + (self.col_offset + local_c))
        } else {
            None
        }
    }

    /// Returns `true` if this quadrant has logical zero-padding along rows or columns.
    #[inline]
    pub const fn needs_padding(&self) -> bool {
        self.rows < self.padded_rows || self.cols < self.padded_cols
    }
}

/// Native CuTe `(shape, stride)` coordinate layout with col-major logical linearization.
///
/// For modes `(s_0, s_1, ..., s_{r-1}) : (d_0, d_1, ..., d_{r-1})`, a logical linear index
/// `idx in 0..size()` decomposes in CuTe col-major order:
/// `c_0 = idx % s_0`, `c_1 = (idx / s_0) % s_1`, ..., and maps to memory offset
/// `L(idx) = sum_i c_i * d_i`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CuteLayout {
    shape: Vec<usize>,
    stride: Vec<usize>,
}

impl CuteLayout {
    /// Constructs a validated `CuteLayout` from explicit `shape` and `stride` vectors.
    pub fn new(shape: Vec<usize>, stride: Vec<usize>) -> ComputeResult<Self> {
        if shape.is_empty() || shape.len() != stride.len() {
            return Err(ComputeError::InvalidArgument(
                "CuteLayout requires non-empty shape and stride with identical rank",
            ));
        }
        let mut total_size = 1usize;
        let mut max_off = 0usize;
        for (&s, &d) in shape.iter().zip(stride.iter()) {
            if s == 0 {
                return Err(ComputeError::InvalidArgument(
                    "CuteLayout dimensions must be strictly positive",
                ));
            }
            total_size = total_size
                .checked_mul(s)
                .ok_or(ComputeError::InvalidArgument("CuteLayout size overflow"))?;
            let term = (s - 1)
                .checked_mul(d)
                .ok_or(ComputeError::InvalidArgument("CuteLayout cosize overflow"))?;
            max_off = max_off
                .checked_add(term)
                .ok_or(ComputeError::InvalidArgument("CuteLayout cosize overflow"))?;
        }
        let _ = total_size;
        max_off
            .checked_add(1)
            .ok_or(ComputeError::InvalidArgument("CuteLayout cosize overflow"))?;
        Ok(Self { shape, stride })
    }

    /// Constructs a compact row-major layout where the rightmost mode has stride `1`.
    pub fn row_major(shape: &[usize]) -> ComputeResult<Self> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(ComputeError::InvalidArgument(
                "CuteLayout::row_major requires non-empty strictly positive shape",
            ));
        }
        let mut stride = vec![1usize; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            stride[i] = stride[i + 1]
                .checked_mul(shape[i + 1])
                .ok_or(ComputeError::InvalidArgument("CuteLayout row_major stride overflow"))?;
        }
        Self::new(shape.to_vec(), stride)
    }

    /// Constructs a compact column-major layout where the leftmost mode has stride `1`.
    pub fn col_major(shape: &[usize]) -> ComputeResult<Self> {
        if shape.is_empty() || shape.contains(&0) {
            return Err(ComputeError::InvalidArgument(
                "CuteLayout::col_major requires non-empty strictly positive shape",
            ));
        }
        let mut stride = vec![1usize; shape.len()];
        for i in 1..shape.len() {
            stride[i] = stride[i - 1]
                .checked_mul(shape[i - 1])
                .ok_or(ComputeError::InvalidArgument("CuteLayout col_major stride overflow"))?;
        }
        Self::new(shape.to_vec(), stride)
    }

    /// Mode extents.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Mode strides.
    #[inline]
    pub fn stride(&self) -> &[usize] {
        &self.stride
    }

    /// Number of modes (rank).
    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Total logical domain cardinality `prod_i shape[i]`.
    #[inline]
    pub fn size(&self) -> usize {
        self.shape.iter().copied().product()
    }

    /// Codomain span `1 + sum_i (shape[i] - 1) * stride[i]`.
    #[inline]
    pub fn cosize(&self) -> usize {
        let mut max_off = 0usize;
        for (&s, &d) in self.shape.iter().zip(self.stride.iter()) {
            max_off += (s - 1) * d;
        }
        max_off + 1
    }

    /// Returns `true` if the layout bijectively covers `[0..self.size())` with no gaps or overlaps.
    pub fn is_contiguous(&self) -> bool {
        let mut modes: Vec<(usize, usize)> = self
            .shape
            .iter()
            .copied()
            .zip(self.stride.iter().copied())
            .filter(|&(s, _)| s > 1)
            .collect();
        if modes.is_empty() {
            return true;
        }
        if modes.iter().any(|&(_, d)| d == 0) {
            return false;
        }
        modes.sort_by_key(|&(s, d)| (d, s));
        let mut expected = 1usize;
        for (s, d) in modes {
            if d != expected {
                return false;
            }
            match expected.checked_mul(s) {
                Some(next) => expected = next,
                None => return false,
            }
        }
        true
    }

    /// Evaluates the memory offset for a multi-dimensional coordinate `coord`.
    pub fn coord_to_offset(&self, coord: &[usize]) -> ComputeResult<usize> {
        if coord.len() != self.shape.len() {
            return Err(ComputeError::InvalidArgument(
                "CuteLayout::coord_to_offset coordinate rank mismatch",
            ));
        }
        let mut offset = 0usize;
        for ((&c, &s), &d) in coord.iter().zip(self.shape.iter()).zip(self.stride.iter()) {
            if c >= s {
                return Err(ComputeError::InvalidArgument(
                    "CuteLayout::coord_to_offset coordinate out of bounds",
                ));
            }
            let term = c
                .checked_mul(d)
                .ok_or(ComputeError::InvalidArgument("CuteLayout offset overflow"))?;
            offset = offset
                .checked_add(term)
                .ok_or(ComputeError::InvalidArgument("CuteLayout offset overflow"))?;
        }
        Ok(offset)
    }

    /// Decomposes a 1D logical index `idx in 0..self.size()` into a CuTe col-major coordinate.
    pub fn linear_to_coord(&self, idx: usize) -> ComputeResult<Vec<usize>> {
        if idx >= self.size() {
            return Err(ComputeError::InvalidArgument(
                "CuteLayout::linear_to_coord index out of bounds",
            ));
        }
        let mut rem = idx;
        let mut coord = Vec::with_capacity(self.shape.len());
        for &s in &self.shape {
            coord.push(rem % s);
            rem /= s;
        }
        Ok(coord)
    }

    /// Maps a 1D CuTe col-major logical index `idx in 0..self.size()` to its memory offset.
    pub fn linear_to_offset(&self, idx: usize) -> ComputeResult<usize> {
        if idx >= self.size() {
            return Err(ComputeError::InvalidArgument(
                "CuteLayout::linear_to_offset index out of bounds",
            ));
        }
        let mut rem = idx;
        let mut offset = 0usize;
        for (&s, &d) in self.shape.iter().zip(self.stride.iter()) {
            let c = rem % s;
            rem /= s;
            offset += c * d;
        }
        Ok(offset)
    }

    /// Coalesces adjacent modes `(s_i, d_i)` and `(s_{i+1}, d_{i+1})` whenever
    /// `d_{i+1} == s_i * d_i` and drops unit modes (`s == 1`), strictly preserving
    /// `linear_to_offset(idx)` for every `idx in 0..self.size()`.
    pub fn coalesce(&self) -> Self {
        let mut out_s: Vec<usize> = Vec::with_capacity(self.shape.len());
        let mut out_d: Vec<usize> = Vec::with_capacity(self.stride.len());

        for (&s, &d) in self.shape.iter().zip(self.stride.iter()) {
            if s == 1 {
                continue;
            }
            if let (Some(prev_s), Some(&prev_d)) = (out_s.last_mut(), out_d.last()) {
                if prev_s.checked_mul(prev_d) == Some(d) {
                    if let Some(merged) = prev_s.checked_mul(s) {
                        *prev_s = merged;
                        continue;
                    }
                }
            }
            out_s.push(s);
            out_d.push(d);
        }

        if out_s.is_empty() {
            Self {
                shape: vec![1],
                stride: vec![0],
            }
        } else {
            Self {
                shape: out_s,
                stride: out_d,
            }
        }
    }

    /// Builds the exact CuTe complement layout covering unmapped codomain strides up to
    /// `cotarget` so that `(self, complement(self, cotarget))` is injective and spans `cotarget`.
    pub fn complement(&self, cotarget: usize) -> ComputeResult<Self> {
        if cotarget == 0 {
            return Err(ComputeError::InvalidArgument(
                "CuteLayout::complement requires cotarget >= 1",
            ));
        }

        let mut active: Vec<(usize, usize)> = self
            .stride
            .iter()
            .copied()
            .zip(self.shape.iter().copied())
            .filter(|&(d, s)| s > 1 && d > 0)
            .collect();
        active.sort_unstable();

        let mut res_s: Vec<usize> = Vec::with_capacity(active.len() + 1);
        let mut res_d: Vec<usize> = Vec::with_capacity(active.len() + 1);
        let mut curr_stride = 1usize;

        for (d, s) in active {
            if d < curr_stride || d % curr_stride != 0 {
                return Err(ComputeError::InvalidArgument(
                    "CuteLayout::complement requires non-overlapping divisible strides",
                ));
            }
            let gap = d / curr_stride;
            if gap > 1 {
                res_s.push(gap);
                res_d.push(curr_stride);
            }
            curr_stride = s
                .checked_mul(d)
                .ok_or(ComputeError::InvalidArgument("CuteLayout::complement stride overflow"))?;
        }

        if cotarget > curr_stride {
            let tail = cotarget.div_ceil(curr_stride);
            if tail > 1 {
                res_s.push(tail);
                res_d.push(curr_stride);
            }
        }

        if res_s.is_empty() {
            Self::new(vec![1], vec![0])
        } else {
            Ok(Self::new(res_s, res_d)?.coalesce())
        }
    }

    /// Single-mode CuTe functional composition `coalesced_self ∘ (s_b : d_b)`.
    fn compose_single_mode(
        coalesced: &Self,
        s_b: usize,
        d_b: usize,
        out_s: &mut Vec<usize>,
        out_d: &mut Vec<usize>,
    ) -> ComputeResult<()> {
        if s_b == 1 {
            out_s.push(1);
            out_d.push(0);
            return Ok(());
        }
        if d_b == 0 {
            out_s.push(s_b);
            out_d.push(0);
            return Ok(());
        }

        let mut rem_s = s_b;
        let mut rem_d = d_b;
        let m = coalesced.shape.len();

        for i in 0..m {
            let s_i = coalesced.shape[i];
            let d_i = coalesced.stride[i];
            let is_last = i + 1 == m;

            if is_last {
                let eff_d = rem_d.checked_mul(d_i).ok_or(ComputeError::InvalidArgument(
                    "CuteLayout::composition stride overflow",
                ))?;
                out_s.push(rem_s);
                out_d.push(eff_d);
                rem_s = 1;
                break;
            }

            if rem_d >= s_i {
                if rem_d % s_i != 0 {
                    return Err(ComputeError::InvalidArgument(
                        "CuteLayout::composition stride not divisible by mode shape",
                    ));
                }
                rem_d /= s_i;
                continue;
            }

            // rem_d < s_i: check whether all remaining steps fit strictly inside mode i
            let max_in_mode = (rem_s - 1)
                .checked_mul(rem_d)
                .ok_or(ComputeError::InvalidArgument(
                    "CuteLayout::composition coordinate span overflow",
                ))?;
            if max_in_mode < s_i {
                let eff_d = rem_d.checked_mul(d_i).ok_or(ComputeError::InvalidArgument(
                    "CuteLayout::composition stride overflow",
                ))?;
                out_s.push(rem_s);
                out_d.push(eff_d);
                rem_s = 1;
                break;
            }

            // Mode split across boundary into mode i + 1
            if s_i % rem_d != 0 {
                return Err(ComputeError::InvalidArgument(
                    "CuteLayout::composition mode shape not divisible by stride",
                ));
            }
            let new_s_i = s_i / rem_d;
            if rem_s % new_s_i != 0 {
                return Err(ComputeError::InvalidArgument(
                    "CuteLayout::composition rhs mode size not divisible across mode split",
                ));
            }
            let eff_d = rem_d.checked_mul(d_i).ok_or(ComputeError::InvalidArgument(
                "CuteLayout::composition stride overflow",
            ))?;
            if new_s_i > 1 {
                out_s.push(new_s_i);
                out_d.push(eff_d);
            }
            rem_s /= new_s_i;
            rem_d = 1;
        }

        if rem_s > 1 {
            return Err(ComputeError::InvalidArgument(
                "CuteLayout::composition failed to consume rhs mode",
            ));
        }
        Ok(())
    }

    /// Exact CuTe functional layout composition `R = self ∘ rhs` satisfying
    /// `R(i) == self(rhs(i))` for every `i in 0..rhs.size()`.
    pub fn composition(&self, rhs: &Self) -> ComputeResult<Self> {
        let lhs = self.coalesce();
        let mut out_s = Vec::with_capacity(lhs.rank() + rhs.rank());
        let mut out_d = Vec::with_capacity(lhs.rank() + rhs.rank());

        for (&s_b, &d_b) in rhs.shape.iter().zip(rhs.stride.iter()) {
            Self::compose_single_mode(&lhs, s_b, d_b, &mut out_s, &mut out_d)?;
        }
        if out_s.is_empty() {
            return Self::new(vec![1], vec![0]);
        }
        Self::new(out_s, out_d)
    }

    /// CuTe logical divide `self ⊘ tiler -> (tile_layout, rest_layout)`.
    ///
    /// Computes `rest_tiler = tiler.complement(self.size())` and returns
    /// `(self.composition(tiler), self.composition(&rest_tiler))`, partitioning the domain so
    /// `(tile_idx, rest_idx)` bijectively reproduces `self`.
    pub fn logical_divide(&self, tiler: &Self) -> ComputeResult<(Self, Self)> {
        let rest_tiler = tiler.complement(self.size())?;
        let tile_layout = self.composition(tiler)?;
        let rest_layout = self.composition(&rest_tiler)?;
        Ok((tile_layout, rest_layout))
    }

    /// Builds exact zero-copy 2×2 quadrant coordinate descriptors `[Q00, Q01, Q10, Q11]`
    /// for Strassen-Winograd recursion over a row-major `[rows, cols]` matrix.
    pub fn quadrant_views_2x2(
        rows: usize,
        cols: usize,
    ) -> ComputeResult<[CuteQuadrantSlice; 4]> {
        quadrant_views_2x2(rows, cols)
    }
}

/// Builds exact zero-copy 2×2 quadrant coordinate descriptors `[Q00, Q01, Q10, Q11]`
/// for Strassen-Winograd recursion over a row-major `[rows, cols]` matrix.
pub fn quadrant_views_2x2(rows: usize, cols: usize) -> ComputeResult<[CuteQuadrantSlice; 4]> {
    if rows == 0 || cols == 0 {
        return Err(ComputeError::InvalidArgument(
            "quadrant_views_2x2 requires rows >= 1 and cols >= 1",
        ));
    }
    let half_r = rows.div_ceil(2);
    let half_c = cols.div_ceil(2);

    let make = |id: QuadrantId, qr: usize, qc: usize| -> ComputeResult<CuteQuadrantSlice> {
        let row_offset = qr * half_r;
        let col_offset = qc * half_c;
        let actual_rows = rows.saturating_sub(row_offset).min(half_r);
        let actual_cols = cols.saturating_sub(col_offset).min(half_c);
        let layout = CuteLayout::new(vec![half_r, half_c], vec![cols, 1])?;
        Ok(CuteQuadrantSlice {
            id,
            row_offset,
            col_offset,
            rows: actual_rows,
            cols: actual_cols,
            padded_rows: half_r,
            padded_cols: half_c,
            parent_rows: rows,
            parent_cols: cols,
            layout,
        })
    };

    Ok([
        make(QuadrantId::Q00, 0, 0)?,
        make(QuadrantId::Q01, 0, 1)?,
        make(QuadrantId::Q10, 1, 0)?,
        make(QuadrantId::Q11, 1, 1)?,
    ])
}

/// Exact CuTe XOR SMEM swizzle descriptor `Swizzle<B, M, S>`.
///
/// Transforms an element offset via:
/// `apply(offset) = offset ^ (((offset >> (m_base + s_shift)) & ((1 << b_bits) - 1)) << m_base)`.
/// Whenever `s_shift >= b_bits`, `apply` is an exact involution (`apply(apply(x)) == x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwizzleAtom {
    pub b_bits: u32,
    pub m_base: u32,
    pub s_shift: u32,
}

impl SwizzleAtom {
    /// Constructs a validated involutive `SwizzleAtom` (`s_shift >= b_bits`).
    pub fn new(b_bits: u32, m_base: u32, s_shift: u32) -> ComputeResult<Self> {
        if b_bits > 0 && s_shift < b_bits {
            return Err(ComputeError::InvalidArgument(
                "SwizzleAtom requires s_shift >= b_bits to preserve exact involution",
            ));
        }
        let total_bits = m_base
            .checked_add(s_shift)
            .and_then(|v| v.checked_add(b_bits))
            .ok_or(ComputeError::InvalidArgument("SwizzleAtom bit shift overflow"))?;
        if total_bits > usize::BITS {
            return Err(ComputeError::InvalidArgument(
                "SwizzleAtom m_base + s_shift + b_bits exceeds usize bit width",
            ));
        }
        Ok(Self {
            b_bits,
            m_base,
            s_shift,
        })
    }

    /// Identity (no-op) swizzle.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            b_bits: 0,
            m_base: 0,
            s_shift: 0,
        }
    }

    /// CUTLASS 128B bank-conflict-free SMEM swizzle preset for F16 / BF16 (`Swizzle<3, 3, 3>`).
    ///
    /// Operates on 16-byte (`8`-element = `2^3`) vector atoms across 8-bank (`2^3`) 128B rows.
    #[inline]
    pub const fn smem_bank_conflict_free_f16() -> Self {
        Self {
            b_bits: 3,
            m_base: 3,
            s_shift: 3,
        }
    }

    /// CUTLASS 128B bank-conflict-free SMEM swizzle preset for FP8 (`Swizzle<3, 4, 3>`).
    ///
    /// Operates on 16-byte (`16`-element = `2^4`) vector atoms across 8-bank (`2^3`) 128B rows.
    #[inline]
    pub const fn smem_bank_conflict_free_fp8() -> Self {
        Self {
            b_bits: 3,
            m_base: 4,
            s_shift: 3,
        }
    }

    /// CUTLASS 128B bank-conflict-free SMEM swizzle preset for F32 (`Swizzle<3, 2, 3>`).
    ///
    /// Operates on 16-byte (`4`-element = `2^2`) vector atoms across 8-bank (`2^3`) 128B rows.
    #[inline]
    pub const fn smem_bank_conflict_free_f32() -> Self {
        Self {
            b_bits: 3,
            m_base: 2,
            s_shift: 3,
        }
    }

    /// Applies the exact CuTe XOR swizzle permutation to `offset`.
    #[inline]
    pub const fn apply(&self, offset: usize) -> usize {
        if self.b_bits == 0 {
            return offset;
        }
        let mask = (1usize << self.b_bits) - 1;
        let src_shift = self.m_base + self.s_shift;
        offset ^ (((offset >> src_shift) & mask) << self.m_base)
    }
}

/// Hardware MMA instruction atom matching target Tensor Core / SIMD ISA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TiledMmaAtom {
    Sm80Mma16x8x16F16,
    Sm89Fp8Mma16x8x32,
    Sm90Wgmma64x128x16,
    Sm100Tcgen05Mma128x256,
    Sm120BlockScaledFp4Mma,
    CpuAvx2Fma8x8,
}

impl TiledMmaAtom {
    /// Native `(M, N, K)` instruction shape of this MMA atom.
    #[inline]
    pub const fn tile_mnk(self) -> (usize, usize, usize) {
        match self {
            Self::Sm80Mma16x8x16F16 => (16, 8, 16),
            Self::Sm89Fp8Mma16x8x32 => (16, 8, 32),
            Self::Sm90Wgmma64x128x16 => (64, 128, 16),
            Self::Sm100Tcgen05Mma128x256 => (128, 256, 32),
            Self::Sm120BlockScaledFp4Mma => (16, 8, 64),
            Self::CpuAvx2Fma8x8 => (8, 8, 1),
        }
    }

    /// Selects the exact ISA-compatible [`TiledMmaAtom`] for a given [`GpuArchProfile`].
    #[inline]
    pub const fn for_gpu_profile(profile: GpuArchProfile) -> Self {
        if profile.supports_tcgen05_tmem {
            Self::Sm100Tcgen05Mma128x256
        } else if profile.supports_sm120_block_scaled_mma {
            Self::Sm120BlockScaledFp4Mma
        } else if profile.supports_wgmma {
            Self::Sm90Wgmma64x128x16
        } else {
            match profile.family {
                GpuArchFamily::CudaAdaSm89 => Self::Sm89Fp8Mma16x8x32,
                GpuArchFamily::CudaAmpereDcSm80
                | GpuArchFamily::CudaAmpereConsumerSm86
                | GpuArchFamily::CudaTuringSm75
                | GpuArchFamily::CudaVoltaSm70 => Self::Sm80Mma16x8x16F16,
                _ => Self::CpuAvx2Fma8x8,
            }
        }
    }
}

/// Collective mainloop pipeline schedule across GPU microarchitectures and CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MainloopSchedule {
    MultiStageCpAsync {
        stages: u32,
    },
    WarpSpecializedTmaWgmma {
        producer_warps: u32,
        consumer_warps: u32,
        comm_warps: u32,
    },
    Tcgen05Tmem {
        comm_warps: u32,
    },
    BlockScaledMma {
        comm_warps: u32,
    },
    CpuTiled {
        tile_m: usize,
        tile_n: usize,
        tile_k: usize,
    },
}

impl MainloopSchedule {
    /// Routes a [`GpuArchProfile`] to its ISA-exact CUTLASS 3.x collective mainloop schedule.
    ///
    /// Strictly respects generation boundaries:
    /// - SM100/SM103 Blackwell DC -> `Tcgen05Tmem` (never Hopper `wgmma`)
    /// - SM120/SM121 Blackwell Workstation -> `BlockScaledMma` (never SM100 `tcgen05`, never Hopper `wgmma`)
    /// - SM90 Hopper -> `WarpSpecializedTmaWgmma`
    /// - SM80/SM86/SM89 Ampere & Ada -> `MultiStageCpAsync`
    /// - CPU / non-CUDA -> `CpuTiled`
    #[inline]
    pub const fn for_gpu_profile(profile: GpuArchProfile, enable_comm_warp: bool) -> Self {
        let comm_warps = if enable_comm_warp { 1 } else { 0 };
        if profile.supports_tcgen05_tmem {
            Self::Tcgen05Tmem { comm_warps }
        } else if profile.supports_sm120_block_scaled_mma {
            Self::BlockScaledMma { comm_warps }
        } else if profile.supports_wgmma {
            Self::WarpSpecializedTmaWgmma {
                producer_warps: 4,
                consumer_warps: 8,
                comm_warps,
            }
        } else {
            match profile.family {
                GpuArchFamily::CudaAmpereDcSm80 => Self::MultiStageCpAsync { stages: 4 },
                GpuArchFamily::CudaAdaSm89 | GpuArchFamily::CudaAmpereConsumerSm86 => {
                    Self::MultiStageCpAsync { stages: 3 }
                }
                GpuArchFamily::CudaTuringSm75 | GpuArchFamily::CudaVoltaSm70 => {
                    Self::MultiStageCpAsync { stages: 2 }
                }
                _ => Self::CpuTiled {
                    tile_m: 64,
                    tile_n: 64,
                    tile_k: 32,
                },
            }
        }
    }

    /// Default bank-conflict-free SMEM [`SwizzleAtom`] associated with this mainloop schedule.
    #[inline]
    pub const fn default_swizzle(self) -> SwizzleAtom {
        match self {
            Self::MultiStageCpAsync { .. } => SwizzleAtom::smem_bank_conflict_free_f16(),
            Self::WarpSpecializedTmaWgmma { .. }
            | Self::Tcgen05Tmem { .. }
            | Self::BlockScaledMma { .. } => SwizzleAtom::smem_bank_conflict_free_fp8(),
            Self::CpuTiled { .. } => SwizzleAtom::identity(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cute_coalesce_preserves_every_linear_offset() {
        let cases = vec![
            CuteLayout::new(vec![2, 1, 4, 3], vec![1, 99, 2, 8]).unwrap(),
            CuteLayout::row_major(&[4, 6, 3]).unwrap(),
            CuteLayout::col_major(&[5, 4, 2]).unwrap(),
            CuteLayout::new(vec![2, 3, 4], vec![0, 0, 5]).unwrap(),
            CuteLayout::new(vec![1, 1, 1], vec![4, 8, 16]).unwrap(),
            CuteLayout::new(vec![6, 2], vec![8, 2]).unwrap(),
        ];

        for layout in cases {
            let coal = layout.coalesce();
            assert_eq!(coal.size(), layout.size());
            assert!(coal.rank() <= layout.rank());
            for idx in 0..layout.size() {
                assert_eq!(
                    coal.linear_to_offset(idx).unwrap(),
                    layout.linear_to_offset(idx).unwrap(),
                    "coalesce mismatch at idx={idx} for layout={layout:?} -> {coal:?}"
                );
            }
        }

        // Exact expected merges
        let col_merged = CuteLayout::col_major(&[4, 8, 2]).unwrap().coalesce();
        assert_eq!(col_merged.shape(), &[64]);
        assert_eq!(col_merged.stride(), &[1]);
        assert!(col_merged.is_contiguous());

        let unit_dropped = CuteLayout::new(vec![2, 1, 4], vec![3, 42, 6])
            .unwrap()
            .coalesce();
        assert_eq!(unit_dropped.shape(), &[8]);
        assert_eq!(unit_dropped.stride(), &[3]);
    }

    #[test]
    fn test_cute_complement_disjointness_and_coverage() {
        let cases = vec![
            (CuteLayout::new(vec![4], vec![2]).unwrap(), 24usize),
            (CuteLayout::new(vec![2, 2], vec![1, 4]).unwrap(), 16usize),
            (CuteLayout::new(vec![4], vec![1]).unwrap(), 12usize),
            (CuteLayout::new(vec![3], vec![4]).unwrap(), 24usize),
            (CuteLayout::new(vec![4], vec![1]).unwrap(), 4usize),
        ];

        for (layout, cotarget) in cases {
            let comp = layout.complement(cotarget).unwrap();
            assert_eq!(layout.size() * comp.size(), cotarget);

            let mut seen = vec![false; cotarget];
            for a in 0..layout.size() {
                let oa = layout.linear_to_offset(a).unwrap();
                for b in 0..comp.size() {
                    let ob = comp.linear_to_offset(b).unwrap();
                    // Disjointness: A(a) == B(b) iff both are 0
                    if oa == ob {
                        assert_eq!(oa, 0, "non-zero collision between layout and complement");
                    }
                    let sum = oa + ob;
                    assert!(sum < cotarget, "sum {sum} exceeded cotarget {cotarget}");
                    assert!(!seen[sum], "duplicate offset {sum} in (layout, complement)");
                    seen[sum] = true;
                }
            }
            assert!(
                seen.iter().all(|&v| v),
                "complement failed to cover [0..{cotarget})"
            );
        }
    }

    #[test]
    fn test_cute_composition_functional_identity() {
        // Canonical CuTe tutorial example: (6, 2):(8, 2) o (4, 3):(3, 1) == (2, 2, 3):(24, 2, 8)
        let a = CuteLayout::new(vec![6, 2], vec![8, 2]).unwrap();
        let b = CuteLayout::new(vec![4, 3], vec![3, 1]).unwrap();
        let r = a.composition(&b).unwrap();
        assert_eq!(r.shape(), &[2, 2, 3]);
        assert_eq!(r.stride(), &[24, 2, 8]);
        assert_eq!(r.size(), b.size());
        for i in 0..b.size() {
            let bi = b.linear_to_offset(i).unwrap();
            let want = a.linear_to_offset(bi).unwrap();
            let got = r.linear_to_offset(i).unwrap();
            assert_eq!(got, want, "composition mismatch at i={i}: got={got}, want={want}");
        }

        // Row-major matrix composed with strided sub-tile
        let mat = CuteLayout::row_major(&[8, 4]).unwrap();
        let tile = CuteLayout::new(vec![4, 2], vec![1, 8]).unwrap();
        let comp = mat.composition(&tile).unwrap();
        for i in 0..tile.size() {
            let ti = tile.linear_to_offset(i).unwrap();
            assert_eq!(
                comp.linear_to_offset(i).unwrap(),
                mat.linear_to_offset(ti).unwrap()
            );
        }

        // Broadcast mode composition
        let bcast = CuteLayout::new(vec![4, 3], vec![0, 1]).unwrap();
        let rhs = CuteLayout::new(vec![6], vec![2]).unwrap();
        let r_bcast = bcast.composition(&rhs).unwrap();
        for i in 0..rhs.size() {
            let ri = rhs.linear_to_offset(i).unwrap();
            assert_eq!(
                r_bcast.linear_to_offset(i).unwrap(),
                bcast.linear_to_offset(ri).unwrap()
            );
        }
    }

    #[test]
    fn test_cute_logical_divide_bijective_roundtrip() {
        let layouts = vec![
            (
                CuteLayout::row_major(&[8, 4]).unwrap(),
                CuteLayout::new(vec![4], vec![1]).unwrap(),
            ),
            (
                CuteLayout::col_major(&[8, 6]).unwrap(),
                CuteLayout::new(vec![4, 2], vec![1, 8]).unwrap(),
            ),
            (
                CuteLayout::new(vec![6, 4], vec![8, 2]).unwrap(),
                CuteLayout::new(vec![3], vec![2]).unwrap(),
            ),
        ];

        for (layout, tiler) in layouts {
            let rest_tiler = tiler.complement(layout.size()).unwrap();
            let (tile_layout, rest_layout) = layout.logical_divide(&tiler).unwrap();
            assert_eq!(tile_layout.size() * rest_layout.size(), layout.size());

            let mut visited_a_idx = vec![false; layout.size()];
            for tile_idx in 0..tile_layout.size() {
                for rest_idx in 0..rest_layout.size() {
                    let a_idx = tiler.linear_to_offset(tile_idx).unwrap()
                        + rest_tiler.linear_to_offset(rest_idx).unwrap();
                    assert!(!visited_a_idx[a_idx], "logical_divide not bijective at {a_idx}");
                    visited_a_idx[a_idx] = true;

                    let divided_off = tile_layout.linear_to_offset(tile_idx).unwrap()
                        + rest_layout.linear_to_offset(rest_idx).unwrap();
                    let orig_off = layout.linear_to_offset(a_idx).unwrap();
                    assert_eq!(
                        divided_off, orig_off,
                        "logical_divide offset mismatch for ({tile_idx}, {rest_idx})"
                    );
                }
            }
            assert!(visited_a_idx.iter().all(|&v| v));
        }
    }

    #[test]
    fn test_swizzle_atom_exact_involution() {
        let atoms = [
            SwizzleAtom::identity(),
            SwizzleAtom::smem_bank_conflict_free_f16(),
            SwizzleAtom::smem_bank_conflict_free_fp8(),
            SwizzleAtom::smem_bank_conflict_free_f32(),
            SwizzleAtom::new(4, 2, 4).unwrap(),
        ];
        for atom in atoms {
            let mut seen = std::collections::HashSet::with_capacity(4096);
            for x in 0..4096usize {
                let y = atom.apply(x);
                assert_eq!(
                    atom.apply(y),
                    x,
                    "SwizzleAtom {atom:?} failed involution at x={x}"
                );
                assert!(seen.insert(y), "SwizzleAtom {atom:?} not bijective at x={x}");
            }
        }
        // Invalid overlapping swizzle rejected
        assert!(SwizzleAtom::new(3, 2, 2).is_err());
    }

    #[test]
    fn test_quadrant_views_2x2_and_mainloop_schedule_profiles() {
        // Odd 17x13 matrix -> 9x7 padded quadrants
        let qs = CuteLayout::quadrant_views_2x2(17, 13).unwrap();
        assert_eq!(qs[0].rows, 9);
        assert_eq!(qs[0].cols, 7);
        assert!(!qs[0].needs_padding());
        assert_eq!(qs[1].rows, 9);
        assert_eq!(qs[1].cols, 6);
        assert!(qs[1].needs_padding());
        assert_eq!(qs[2].rows, 8);
        assert_eq!(qs[2].cols, 7);
        assert!(qs[2].needs_padding());
        assert_eq!(qs[3].rows, 8);
        assert_eq!(qs[3].cols, 6);
        assert!(qs[3].needs_padding());
        assert_eq!(qs[3].parent_offset(7, 5), Some(16 * 13 + 12));
        assert_eq!(qs[3].parent_offset(8, 5), None);

        // GPU architecture routing sanity across SM80 / SM89 / SM90 / SM100 / SM120 / CPU
        assert_eq!(
            MainloopSchedule::for_gpu_profile(GpuArchProfile::from_cuda_sm(8, 0), false),
            MainloopSchedule::MultiStageCpAsync { stages: 4 }
        );
        assert_eq!(
            MainloopSchedule::for_gpu_profile(GpuArchProfile::from_cuda_sm(8, 9), false),
            MainloopSchedule::MultiStageCpAsync { stages: 3 }
        );
        assert_eq!(
            MainloopSchedule::for_gpu_profile(GpuArchProfile::from_cuda_sm(9, 0), true),
            MainloopSchedule::WarpSpecializedTmaWgmma {
                producer_warps: 4,
                consumer_warps: 8,
                comm_warps: 1,
            }
        );
        assert_eq!(
            MainloopSchedule::for_gpu_profile(GpuArchProfile::from_cuda_sm(10, 0), true),
            MainloopSchedule::Tcgen05Tmem { comm_warps: 1 }
        );
        assert_eq!(
            MainloopSchedule::for_gpu_profile(GpuArchProfile::from_cuda_sm(12, 0), true),
            MainloopSchedule::BlockScaledMma { comm_warps: 1 }
        );
        assert_eq!(
            TiledMmaAtom::for_gpu_profile(GpuArchProfile::from_cuda_sm(12, 0)),
            TiledMmaAtom::Sm120BlockScaledFp4Mma
        );
        assert_eq!(
            TiledMmaAtom::for_gpu_profile(GpuArchProfile::cpu_default()),
            TiledMmaAtom::CpuAvx2Fma8x8
        );
    }
}
