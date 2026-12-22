//! Generic 1..=7-bit Packed Sub-Byte Float Codec (`PackedSubByteCodec`).

use crate::format::{CompactFloatSpec, StorageFormat};
use crate::quant::spec::ScaleStorageMode;
use crate::quant::weight_only::{QuantCodecError, QuantCodecPair};
use crate::softfloat::{FloatSpec, RoundingMode};

use super::{decode_validated, encode_validated, gcd_usize, MicroscalingError};

// ============================================================================
// 3. PackedSubByteCodec (4B repr(transparent) CompactFloatSpec, 1..=7 bits)
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedSubByteCodec {
    spec: CompactFloatSpec,
}

impl PackedSubByteCodec {
    pub const fn new(spec: CompactFloatSpec) -> Result<Self, MicroscalingError> {
        let bits = spec.total_bits();
        if bits == 0 || bits >= 8 {
            return Err(MicroscalingError::NotSubByteSpec { total_bits: bits });
        }
        Ok(Self { spec })
    }

    pub const fn from_float_spec(spec: FloatSpec) -> Result<Self, MicroscalingError> {
        match CompactFloatSpec::from_spec(spec) {
            Ok(c) => Self::new(c),
            Err(e) => Err(MicroscalingError::InvalidFloatSpec(e)),
        }
    }

    pub const fn compact_spec(self) -> CompactFloatSpec {
        self.spec
    }

    pub const fn float_spec(self) -> FloatSpec {
        self.spec.unpack()
    }

    pub const fn bit_width(self) -> u8 {
        self.spec.total_bits()
    }

    pub const fn group_elements(self) -> usize {
        let w = self.bit_width() as usize;
        8 / gcd_usize(w, 8)
    }

    pub const fn group_bytes(self) -> usize {
        let w = self.bit_width() as usize;
        w / gcd_usize(w, 8)
    }

    pub const fn checked_packed_bytes(self, numel: usize) -> Result<usize, MicroscalingError> {
        let ge = self.group_elements();
        if numel % ge != 0 {
            return Err(MicroscalingError::UnalignedElementCount {
                align_elems: ge,
                actual: numel,
            });
        }
        let groups = numel / ge;
        match groups.checked_mul(self.group_bytes()) {
            Some(b) => Ok(b),
            None => Err(MicroscalingError::ByteSizeOverflow { numel }),
        }
    }

    pub fn read_raw_bits_at(self, src: &[u8], idx: usize) -> Result<u8, MicroscalingError> {
        let w = self.bit_width() as usize;
        let bit_off = idx
            .checked_mul(w)
            .ok_or(MicroscalingError::ByteSizeOverflow { numel: idx })?;
        let byte_idx = bit_off / 8;
        let bit_in_byte = bit_off % 8;
        let mask = ((1u16 << w) - 1) as u8;
        if byte_idx >= src.len() {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: byte_idx + 1,
                actual: src.len(),
            });
        }
        let low = (src[byte_idx] as u16) >> bit_in_byte;
        let combined = if bit_in_byte + w > 8 {
            if byte_idx + 1 >= src.len() {
                return Err(MicroscalingError::DataBufferLenMismatch {
                    expected: byte_idx + 2,
                    actual: src.len(),
                });
            }
            low | ((src[byte_idx + 1] as u16) << (8 - bit_in_byte))
        } else {
            low
        };
        Ok((combined as u8) & mask)
    }

    pub fn write_raw_bits_at(
        self,
        dst: &mut [u8],
        idx: usize,
        raw: u8,
    ) -> Result<(), MicroscalingError> {
        let w = self.bit_width() as usize;
        let bit_off = idx
            .checked_mul(w)
            .ok_or(MicroscalingError::ByteSizeOverflow { numel: idx })?;
        let byte_idx = bit_off / 8;
        let bit_in_byte = bit_off % 8;
        let mask = (1u16 << w) - 1;
        let val = (raw as u16) & mask;
        if byte_idx >= dst.len() {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: byte_idx + 1,
                actual: dst.len(),
            });
        }
        let clear_lo = !(mask << bit_in_byte) as u8;
        dst[byte_idx] = (dst[byte_idx] & clear_lo) | ((val << bit_in_byte) as u8);
        if bit_in_byte + w > 8 {
            if byte_idx + 1 >= dst.len() {
                return Err(MicroscalingError::DataBufferLenMismatch {
                    expected: byte_idx + 2,
                    actual: dst.len(),
                });
            }
            let hi_shift = 8 - bit_in_byte;
            let clear_hi = !(mask >> hi_shift) as u8;
            dst[byte_idx + 1] = (dst[byte_idx + 1] & clear_hi) | ((val >> hi_shift) as u8);
        }
        Ok(())
    }

    pub fn encode_slice(
        self,
        src: &[f32],
        dst: &mut [u8],
        rnd: RoundingMode,
    ) -> Result<(), MicroscalingError> {
        let req = self.checked_packed_bytes(src.len())?;
        if dst.len() != req {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: req,
                actual: dst.len(),
            });
        }
        dst.fill(0);
        let fspec = self.float_spec();
        for (i, &v) in src.iter().enumerate() {
            let bits = encode_validated(v, fspec, rnd, i as u64);
            self.write_raw_bits_at(dst, i, bits)?;
        }
        Ok(())
    }

    pub fn decode_slice(self, src: &[u8], dst: &mut [f32]) -> Result<(), MicroscalingError> {
        let req = self.checked_packed_bytes(dst.len())?;
        if src.len() != req {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: req,
                actual: src.len(),
            });
        }
        let fspec = self.float_spec();
        for (i, out) in dst.iter_mut().enumerate() {
            let raw = self.read_raw_bits_at(src, i)?;
            *out = decode_validated(raw, fspec);
        }
        Ok(())
    }
}


impl QuantCodecPair for PackedSubByteCodec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::PackedSubByte(self.spec)
    }
    fn block_elements(&self) -> usize {
        self.group_elements()
    }
    fn block_bytes(&self) -> usize {
        self.group_bytes()
    }
    fn scale_storage_mode(&self) -> ScaleStorageMode {
        ScaleStorageMode::Unscaled
    }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        self.checked_packed_bytes(numel)
            .map_err(QuantCodecError::Microscaling)
    }
    fn required_scale_f32s(&self, _numel: usize) -> Result<usize, QuantCodecError> {
        Ok(0)
    }
    fn encode_from_f32(
        &self,
        src: &[f32],
        dst: &mut [u8],
        _s_out: &mut [f32],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        self.encode_slice(src, dst, rnd)
            .map_err(QuantCodecError::Microscaling)
    }
    fn decode_to_f32(
        &self,
        src: &[u8],
        _scale: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        self.decode_slice(src, dst)
            .map_err(QuantCodecError::Microscaling)
    }
    fn dot_f32(
        &self,
        q_lhs: &[u8],
        _lhs_scale: &[f32],
        rhs_f32: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let req = self.required_dst_bytes(rhs_f32.len())?;
        if q_lhs.len() != req {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req,
                actual: q_lhs.len(),
            });
        }
        let fspec = self.float_spec();
        let mut acc = 0.0f32;
        for (i, &r) in rhs_f32.iter().enumerate() {
            let raw = self
                .read_raw_bits_at(q_lhs, i)
                .map_err(QuantCodecError::Microscaling)?;
            acc += decode_validated(raw, fspec) * r;
        }
        Ok(acc)
    }
}

