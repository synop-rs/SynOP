//! `005`: 64-bit `BitPackedWord`, O(popcount) CTZ `ActiveBitIter`,
//! `BitPackedSliceCodec`, and zero-`libm` rational `SurrogateEvaluator`.

use core::fmt;

/// 64-bit LSB-first 1-bit packed word (`32x` HBM reduction vs `f32`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BitPackedWord(pub u64);

const _: () = {
    assert!(core::mem::size_of::<BitPackedWord>() == 8);
    assert!(core::mem::align_of::<BitPackedWord>() == 8);
    assert!(core::mem::size_of::<ActiveBitIter>() == 8);
    assert!(core::mem::size_of::<SurrogateKind>() == 4);
    assert!(core::mem::size_of::<Option<SurrogateKind>>() == 4);
    assert!(core::mem::size_of::<SurrogateParams>() == 16);
    assert!(core::mem::align_of::<SurrogateParams>() == 4);
};

impl BitPackedWord {
    pub const BITS: usize = 64;
    pub const ZERO: Self = Self(0);
    pub const ALL_ONES: Self = Self(u64::MAX);

    pub const fn from_u64(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u64 {
        self.0
    }

    pub const fn get(self, bit: usize) -> Result<bool, BitPackError> {
        if bit >= Self::BITS {
            return Err(BitPackError::BitIndexOutOfBounds { bit });
        }
        Ok(((self.0 >> bit) & 1) != 0)
    }

    pub const fn with_bit(self, bit: usize, val: bool) -> Result<Self, BitPackError> {
        if bit >= Self::BITS {
            return Err(BitPackError::BitIndexOutOfBounds { bit });
        }
        let mask = 1u64 << bit;
        if val {
            Ok(Self(self.0 | mask))
        } else {
            Ok(Self(self.0 & !mask))
        }
    }

    pub const fn popcount(self) -> u32 {
        self.0.count_ones()
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn active_bits(self) -> ActiveBitIter {
        ActiveBitIter { rem: self.0 }
    }

    pub const fn from_bools_64(src: &[bool; 64]) -> Self {
        let mut word = 0u64;
        let mut i = 0usize;
        while i < 64 {
            if src[i] {
                word |= 1u64 << i;
            }
            i += 1;
        }
        Self(word)
    }

    pub fn from_f32_threshold(src: &[f32; 64], threshold: f32) -> Self {
        let mut word = 0u64;
        for (i, &v) in src.iter().enumerate() {
            if v >= threshold {
                word |= 1u64 << i;
            }
        }
        Self(word)
    }

    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    pub const fn from_le_bytes(b: [u8; 8]) -> Self {
        Self(u64::from_le_bytes(b))
    }
}

/// Zero-heap `O(popcount)` CTZ iterator over active bit indices `0..64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveBitIter {
    rem: u64,
}

impl Iterator for ActiveBitIter {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<u8> {
        if self.rem == 0 {
            return None;
        }
        let idx = self.rem.trailing_zeros() as u8;
        self.rem &= self.rem - 1;
        Some(idx)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.rem.count_ones() as usize;
        (n, Some(n))
    }
}

impl ExactSizeIterator for ActiveBitIter {
    #[inline]
    fn len(&self) -> usize {
        self.rem.count_ones() as usize
    }
}

/// Tail-zeroing slice codec for `StorageFormat::BitPacked1`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BitPackedSliceCodec;

impl BitPackedSliceCodec {
    pub const fn required_words(num_bits: u64) -> Result<u64, BitPackError> {
        match num_bits.checked_add(63) {
            Some(n) => Ok(n / 64),
            None => Err(BitPackError::WordCountOverflow { num_bits }),
        }
    }

    pub const fn required_bytes(num_bits: u64) -> Result<u64, BitPackError> {
        match Self::required_words(num_bits) {
            Ok(w) => match w.checked_mul(8) {
                Some(b) => Ok(b),
                None => Err(BitPackError::WordCountOverflow { num_bits }),
            },
            Err(e) => Err(e),
        }
    }

    /// Mask covering valid bits of the final word (`0` if `num_bits == 0`).
    pub const fn tail_mask(num_bits: u64) -> u64 {
        if num_bits == 0 {
            0
        } else {
            let rem = (num_bits % 64) as u32;
            if rem == 0 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            }
        }
    }

    pub fn pack_f32_heaviside(
        src: &[f32],
        threshold: f32,
        dst: &mut [BitPackedWord],
    ) -> Result<u64, BitPackError> {
        let req = Self::required_words(src.len() as u64)? as usize;
        if dst.len() < req {
            return Err(BitPackError::InsufficientWordBuffer {
                required_words: req,
                provided_words: dst.len(),
            });
        }
        let mut active = 0u64;
        for (w_idx, chunk) in src.chunks(64).enumerate() {
            let mut word = 0u64;
            for (b_idx, &v) in chunk.iter().enumerate() {
                if v >= threshold {
                    word |= 1u64 << b_idx;
                }
            }
            dst[w_idx] = BitPackedWord(word);
            active += word.count_ones() as u64;
        }
        Ok(active)
    }

    pub fn pack_bools(src: &[bool], dst: &mut [BitPackedWord]) -> Result<u64, BitPackError> {
        let req = Self::required_words(src.len() as u64)? as usize;
        if dst.len() < req {
            return Err(BitPackError::InsufficientWordBuffer {
                required_words: req,
                provided_words: dst.len(),
            });
        }
        let mut active = 0u64;
        for (w_idx, chunk) in src.chunks(64).enumerate() {
            let mut word = 0u64;
            for (b_idx, &v) in chunk.iter().enumerate() {
                if v {
                    word |= 1u64 << b_idx;
                }
            }
            dst[w_idx] = BitPackedWord(word);
            active += word.count_ones() as u64;
        }
        Ok(active)
    }

    pub fn unpack_to_f32(
        src: &[BitPackedWord],
        num_bits: usize,
        dst: &mut [f32],
    ) -> Result<(), BitPackError> {
        let req = Self::required_words(num_bits as u64)? as usize;
        if src.len() < req {
            return Err(BitPackError::InsufficientWordBuffer {
                required_words: req,
                provided_words: src.len(),
            });
        }
        if dst.len() != num_bits {
            return Err(BitPackError::OutputSliceLenMismatch {
                expected: num_bits,
                actual: dst.len(),
            });
        }
        for (w_idx, chunk) in dst.chunks_mut(64).enumerate() {
            let w = src[w_idx].0;
            for (b_idx, out) in chunk.iter_mut().enumerate() {
                *out = if ((w >> b_idx) & 1) != 0 { 1.0 } else { 0.0 };
            }
        }
        Ok(())
    }

    pub fn count_active_spikes(
        words: &[BitPackedWord],
        num_bits: u64,
    ) -> Result<u64, BitPackError> {
        let req = Self::required_words(num_bits)? as usize;
        if words.len() < req {
            return Err(BitPackError::InsufficientWordBuffer {
                required_words: req,
                provided_words: words.len(),
            });
        }
        if req == 0 {
            return Ok(0);
        }
        let mut sum = 0u64;
        for w in &words[..req - 1] {
            sum += w.popcount() as u64;
        }
        sum += (words[req - 1].0 & Self::tail_mask(num_bits)).count_ones() as u64;
        Ok(sum)
    }

    pub fn firing_rate(words: &[BitPackedWord], num_bits: u64) -> Result<f32, BitPackError> {
        if num_bits == 0 {
            return Ok(0.0);
        }
        let spikes = Self::count_active_spikes(words, num_bits)?;
        Ok((spikes as f64 / num_bits as f64) as f32)
    }
}

/// 4-byte NonZero-niche surrogate gradient family (`0 = INVALID`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurrogateKind {
    ATan = 1,
    FastSigmoid = 2,
    SuperSpike = 3,
    Triangular = 4,
    SteIdentity = 5,
    SteClipped = 6,
}

impl SurrogateKind {
    pub const fn from_abi_u32(raw: u32) -> Result<Self, BitPackError> {
        match raw {
            1 => Ok(Self::ATan),
            2 => Ok(Self::FastSigmoid),
            3 => Ok(Self::SuperSpike),
            4 => Ok(Self::Triangular),
            5 => Ok(Self::SteIdentity),
            6 => Ok(Self::SteClipped),
            other => Err(BitPackError::UnknownSurrogateKind(other)),
        }
    }

    pub const fn abi_u32(self) -> u32 {
        self as u32
    }

    pub const fn default_params(self) -> SurrogateParams {
        let alpha = match self {
            Self::ATan => 2.0,
            Self::FastSigmoid => 25.0,
            Self::SuperSpike => 10.0,
            Self::Triangular => 1.0,
            Self::SteIdentity | Self::SteClipped => 1.0,
        };
        SurrogateParams {
            alpha,
            min_clip: -1.0,
            max_clip: 1.0,
            threshold: 0.0,
        }
    }
}

/// 16-byte `#[repr(C)]` C99 ABI pass-through surrogate gradient parameters.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurrogateParams {
    pub alpha: f32,
    pub min_clip: f32,
    pub max_clip: f32,
    pub threshold: f32,
}

impl SurrogateParams {
    pub fn validate(&self, kind: SurrogateKind) -> Result<(), BitPackError> {
        let invalid_common = !self.threshold.is_finite()
            || !self.alpha.is_finite()
            || !self.min_clip.is_finite()
            || !self.max_clip.is_finite();
        if invalid_common {
            return Err(BitPackError::InvalidSurrogateParams {
                alpha: self.alpha,
                min_clip: self.min_clip,
                max_clip: self.max_clip,
            });
        }
        match kind {
            SurrogateKind::ATan
            | SurrogateKind::FastSigmoid
            | SurrogateKind::SuperSpike
            | SurrogateKind::Triangular => {
                if self.alpha <= 0.0 {
                    return Err(BitPackError::InvalidSurrogateParams {
                        alpha: self.alpha,
                        min_clip: self.min_clip,
                        max_clip: self.max_clip,
                    });
                }
            }
            SurrogateKind::SteClipped => {
                if self.min_clip > self.max_clip {
                    return Err(BitPackError::InvalidSurrogateParams {
                        alpha: self.alpha,
                        min_clip: self.min_clip,
                        max_clip: self.max_clip,
                    });
                }
            }
            SurrogateKind::SteIdentity => {}
        }
        Ok(())
    }
}

/// Zero-`libm` pure rational surrogate gradient evaluator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SurrogateEvaluator;

impl SurrogateEvaluator {
    #[inline]
    pub fn heaviside(u: f32, threshold: f32) -> f32 {
        if u >= threshold {
            1.0
        } else {
            0.0
        }
    }

    #[inline]
    pub fn derivative(kind: SurrogateKind, params: SurrogateParams, u: f32) -> f32 {
        let x = u - params.threshold;
        match kind {
            SurrogateKind::ATan => {
                let t = core::f32::consts::FRAC_PI_2 * params.alpha * x;
                params.alpha / (2.0 * (1.0 + t * t))
            }
            SurrogateKind::FastSigmoid => {
                let d = 1.0 + params.alpha * x.abs();
                1.0 / (d * d)
            }
            SurrogateKind::SuperSpike => {
                let d = params.alpha * x.abs() + 1.0;
                1.0 / (d * d)
            }
            SurrogateKind::Triangular => {
                let g = params.alpha;
                let diff = g - x.abs();
                if diff > 0.0 {
                    diff / (g * g)
                } else {
                    0.0
                }
            }
            SurrogateKind::SteIdentity => 1.0,
            SurrogateKind::SteClipped => {
                if x >= params.min_clip && x <= params.max_clip {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    pub fn vjp_slice(
        kind: SurrogateKind,
        params: SurrogateParams,
        u: &[f32],
        grad_out: &[f32],
        grad_in: &mut [f32],
    ) -> Result<(), BitPackError> {
        params.validate(kind)?;
        if grad_out.len() != u.len() {
            return Err(BitPackError::OutputSliceLenMismatch {
                expected: u.len(),
                actual: grad_out.len(),
            });
        }
        if grad_in.len() != u.len() {
            return Err(BitPackError::OutputSliceLenMismatch {
                expected: u.len(),
                actual: grad_in.len(),
            });
        }
        for ((&ui, &go), gi) in u.iter().zip(grad_out.iter()).zip(grad_in.iter_mut()) {
            *gi = go * Self::derivative(kind, params, ui);
        }
        Ok(())
    }
}

/// Errors produced by `bitpacked.rs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BitPackError {
    WordCountOverflow {
        num_bits: u64,
    },
    InsufficientWordBuffer {
        required_words: usize,
        provided_words: usize,
    },
    OutputSliceLenMismatch {
        expected: usize,
        actual: usize,
    },
    BitIndexOutOfBounds {
        bit: usize,
    },
    UnknownSurrogateKind(u32),
    InvalidSurrogateParams {
        alpha: f32,
        min_clip: f32,
        max_clip: f32,
    },
}

impl fmt::Display for BitPackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WordCountOverflow { num_bits } => {
                write!(f, "BitPacked1 word count overflow for {num_bits} bits")
            }
            Self::InsufficientWordBuffer {
                required_words,
                provided_words,
            } => write!(
                f,
                "insufficient BitPackedWord buffer: need {required_words}, got {provided_words}"
            ),
            Self::OutputSliceLenMismatch { expected, actual } => {
                write!(f, "slice len mismatch: expected {expected}, got {actual}")
            }
            Self::BitIndexOutOfBounds { bit } => {
                write!(f, "bit index {bit} out of bounds for 64-bit word")
            }
            Self::UnknownSurrogateKind(raw) => write!(f, "unknown SurrogateKind ABI value: {raw}"),
            Self::InvalidSurrogateParams {
                alpha,
                min_clip,
                max_clip,
            } => write!(
                f,
                "invalid SurrogateParams (alpha={alpha}, min_clip={min_clip}, max_clip={max_clip})"
            ),
        }
    }
}

impl core::error::Error for BitPackError {}
