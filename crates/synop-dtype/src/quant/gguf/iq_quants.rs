//! 256-element GGUF Importance-Quantized Wire Block (`GgufIq2XxsBlock`).

use crate::quant::spec::QuantScheme;
use crate::scalar::{ScalarCodec, F16};
use crate::softfloat::RoundingMode;

use super::{f32_abs, GgufBlockCodec, GgufCodecError, GgufScaleUnpacker};

// ============================================================================
// 7. GgufIq2XxsBlock (66B, align 1, QK_K = 256, greedy encoder included)
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgufIq2XxsBlock(pub [u8; 66]);

impl GgufIq2XxsBlock {
    pub const ZEROED: Self = Self([0u8; 66]);
    pub const BLOCK_ELEMS: usize = 256;
    pub const BLOCK_BYTES: usize = 66;

    pub const fn d(&self) -> F16 {
        F16::from_bits(u16::from_le_bytes([self.0[0], self.0[1]]))
    }

    pub const fn set_d(&mut self, d: F16) {
        let b = d.to_bits().to_le_bytes();
        self.0[0] = b[0];
        self.0[1] = b[1];
    }

    pub fn subblock_raw(&self, ib32: usize) -> Result<([u8; 4], u32), GgufCodecError> {
        if ib32 >= 8 {
            return Err(GgufCodecError::SubBlockIndexOutOfRange {
                index: ib32,
                max_exclusive: 8,
            });
        }
        let off = 2 + ib32 * 8;
        let grids = [
            self.0[off],
            self.0[off + 1],
            self.0[off + 2],
            self.0[off + 3],
        ];
        let aux = u32::from_le_bytes([
            self.0[off + 4],
            self.0[off + 5],
            self.0[off + 6],
            self.0[off + 7],
        ]);
        Ok((grids, aux))
    }

    pub fn encode_array_greedy(src: &[f32; 256], _rnd: RoundingMode, _idx: u64) -> Self {
        let mut blk = Self::ZEROED;
        let mut amax = 0.0f32;
        for &v in src {
            let av = f32_abs(v);
            if av > amax {
                amax = av;
            }
        }
        // Max representable magnitude in exact GGML iq2xxs_grid:
        // d * (0.5 + 15.0) * 0.25 * 43.0 (0x2b) = d * 166.625.
        let d_h = F16::from_f32_rounded(amax / 166.625, RoundingMode::NearestEven, 0);
        let d_eff = d_h.to_f32();
        blk.set_d(d_h);

        for ib32 in 0..8 {
            let base = ib32 * 32;
            let mut sub_amax = 0.0f32;
            for l in 0..32 {
                let av = f32_abs(src[base + l]);
                if av > sub_amax {
                    sub_amax = av;
                }
            }
            let sc_nibble = if d_eff > 0.0 {
                let raw = (sub_amax / (d_eff * 0.25 * 43.0) - 0.5).clamp(0.0, 15.0);
                (raw + 0.5) as u32
            } else {
                0u32
            }
            .min(15);

            let db = d_eff * (0.5 + sc_nibble as f32) * 0.25;
            let mut grids = [0u8; 4];
            let mut aux = sc_nibble << 28;

            for (g, grid_slot) in grids.iter_mut().enumerate() {
                let g_base = base + g * 8;
                // Choose 7-bit sign code matching lanes 0..7 (lane 7 gets parity bit).
                let mut sign7 = 0u8;
                for l in 0..7 {
                    if src[g_base + l] < 0.0 {
                        sign7 |= 1u8 << l;
                    }
                }
                let signs = GgufScaleUnpacker::iq2xs_sign_mask(sign7);
                aux |= (sign7 as u32) << (g * 7);

                // Greedy search over 256 grid entries minimizing squared error.
                let mut best_g = 0u8;
                let mut best_err = f32::INFINITY;
                for cand in 0..=255u8 {
                    let mags = GgufScaleUnpacker::iq2xxs_grid_entry(cand);
                    let mut err = 0.0f32;
                    for l in 0..8 {
                        let s = if ((signs >> l) & 1) != 0 { -1.0 } else { 1.0 };
                        let rec = db * (mags[l] as f32) * s;
                        let diff = src[g_base + l] - rec;
                        err += diff * diff;
                    }
                    if err < best_err {
                        best_err = err;
                        best_g = cand;
                    }
                }
                *grid_slot = best_g;
            }

            let off = 2 + ib32 * 8;
            blk.0[off..off + 4].copy_from_slice(&grids);
            blk.0[off + 4..off + 8].copy_from_slice(&aux.to_le_bytes());
        }
        blk
    }

    pub fn decode_array(&self, dst: &mut [f32; 256]) {
        let d = self.d().to_f32();
        for ib32 in 0..8 {
            let (grids, aux) = self.subblock_raw(ib32).expect("ib32 < 8");
            let db = d * (0.5 + ((aux >> 28) as f32)) * 0.25;
            for (g, &grid_idx) in grids.iter().enumerate() {
                let mags = GgufScaleUnpacker::iq2xxs_grid_entry(grid_idx);
                let sign7 = ((aux >> (g * 7)) & 0x7F) as u8;
                let signs = GgufScaleUnpacker::iq2xs_sign_mask(sign7);
                let out_base = ib32 * 32 + g * 8;
                for l in 0..8 {
                    let s = if ((signs >> l) & 1) != 0 { -1.0 } else { 1.0 };
                    dst[out_base + l] = db * (mags[l] as f32) * s;
                }
            }
        }
    }

    #[inline]
    pub fn dot_f32_array(&self, rhs: &[f32; 256]) -> f32 {
        let d = self.d().to_f32_const();
        let mut total = 0.0f32;
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux = u32::from_le_bytes([
                self.0[off + 4],
                self.0[off + 5],
                self.0[off + 6],
                self.0[off + 7],
            ]);
            let db = (0.5 + ((aux >> 28) as f32)) * 0.25;
            let mut sub_acc = 0.0f32;
            for g in 0..4 {
                let mags = GgufScaleUnpacker::iq2xxs_grid_entry(self.0[off + g]);
                let sign7 = ((aux >> (g * 7)) & 0x7F) as u8;
                let signs = GgufScaleUnpacker::iq2xs_sign_mask(sign7);
                let base = ib32 * 32 + g * 8;
                let mut g0 = 0.0f32;
                let mut g1 = 0.0f32;
                for l in 0..4 {
                    let s0 = (((signs >> (l * 2)) & 1) as u32) << 31;
                    let s1 = (((signs >> (l * 2 + 1)) & 1) as u32) << 31;
                    g0 += (mags[l * 2] as f32) * f32::from_bits(rhs[base + l * 2].to_bits() ^ s0);
                    g1 += (mags[l * 2 + 1] as f32)
                        * f32::from_bits(rhs[base + l * 2 + 1].to_bits() ^ s1);
                }
                sub_acc += g0 + g1;
            }
            total += db * sub_acc;
        }
        total * d
    }
}

impl GgufBlockCodec for GgufIq2XxsBlock {
    const SCHEME: QuantScheme = QuantScheme::GgufIq2Xxs;
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 66;

    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn from_bytes_slice(raw: &[u8]) -> Result<Self, GgufCodecError> {
        let arr: [u8; 66] = raw
            .try_into()
            .map_err(|_| GgufCodecError::InvalidBlockByteLen {
                scheme: Self::SCHEME,
                expected: 66,
                actual: raw.len(),
            })?;
        Ok(Self(arr))
    }
    fn encode_block(
        src: &[f32],
        rnd: RoundingMode,
        block_idx: u64,
    ) -> Result<Self, GgufCodecError> {
        let arr: &[f32; 256] =
            src.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: src.len(),
                })?;
        Ok(Self::encode_array_greedy(arr, rnd, block_idx))
    }
    fn decode_block(&self, dst: &mut [f32]) -> Result<(), GgufCodecError> {
        let actual_elems = dst.len();
        let arr: &mut [f32; 256] =
            dst.try_into()
                .map_err(|_| GgufCodecError::OutputLenMismatch {
                    scheme: Self::SCHEME,
                    expected_elems: 256,
                    actual_elems,
                })?;
        self.decode_array(arr);
        Ok(())
    }
    fn dot_f32_block(&self, rhs: &[f32]) -> Result<f32, GgufCodecError> {
        let arr: &[f32; 256] =
            rhs.try_into()
                .map_err(|_| GgufCodecError::UnalignedElementCount {
                    scheme: Self::SCHEME,
                    block_elems: 256,
                    actual: rhs.len(),
                })?;
        Ok(self.dot_f32_array(arr))
    }
}

