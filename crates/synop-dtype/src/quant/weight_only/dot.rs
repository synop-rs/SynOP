//! Zero-heap, zero-`libm` Golden Reference Quantized Dot-Product Oracle (`QuantizedDotF32`).

use crate::format::StorageFormat;
use crate::quant::gguf::GgufQ8_0Block;
use crate::quant::microscaling::{
    MicroscalingBlockView, MicroscalingError, Mxfp4Codec, Mxfp6E2M3Codec, Mxfp6E3M2Codec,
    Mxfp8E4M3Codec, Mxfp8E5M2Codec, Nvfp4TwoLevelCodec,
};
use crate::quant::spec::QuantScheme;

use super::{QuantCodecError, QuantCodecPair};

// ============================================================================
// 7. QuantizedDotF32 (Zero-heap, zero-libm golden reference oracle)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantizedDotF32;

impl QuantizedDotF32 {
    pub fn dot_quant_f32(
        c: &dyn QuantCodecPair,
        ql: &[u8],
        sl: &[f32],
        rhs: &[f32],
    ) -> Result<f32, QuantCodecError> {
        c.dot_f32(ql, sl, rhs)
    }

    /// Reference f64-accumulated dot product using a 256-element stack scratch buffer (0 heap).
    pub fn dot_quant_f32_accum_f64(
        c: &dyn QuantCodecPair,
        ql: &[u8],
        sl: &[f32],
        rhs: &[f32],
    ) -> Result<f64, QuantCodecError> {
        let req_d = c.required_dst_bytes(rhs.len())?;
        let req_s = c.required_scale_f32s(rhs.len())?;
        if ql.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: ql.len(),
            });
        }
        if sl.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: sl.len(),
            });
        }
        let blk_e = c.block_elements();
        let blk_b = c.block_bytes();
        if blk_e == 0 || blk_e > 256 {
            return Ok(c.dot_f32(ql, sl, rhs)? as f64);
        }
        let n_blocks = rhs.len() / blk_e;
        let is_nvfp4 = matches!(
            c.storage_format(),
            StorageFormat::BlockQuantized(QuantScheme::Nvfp4E2M1)
        );
        let scales_per_block = if is_nvfp4 {
            1
        } else if n_blocks > 0 {
            req_s / n_blocks
        } else {
            0
        };

        let mut scratch = [0.0f32; 256];
        let mut acc = 0.0f64;
        for b in 0..n_blocks {
            let q_slice = &ql[b * blk_b..(b + 1) * blk_b];
            let dst_slice = &mut scratch[..blk_e];
            if is_nvfp4 {
                let s_pair = [sl[b], sl[n_blocks]];
                c.decode_to_f32(q_slice, &s_pair, dst_slice)?;
            } else {
                let s_slice = &sl[b * scales_per_block..(b + 1) * scales_per_block];
                c.decode_to_f32(q_slice, s_slice, dst_slice)?;
            }
            for i in 0..blk_e {
                acc += (dst_slice[i] as f64) * (rhs[b * blk_e + i] as f64);
            }
        }
        Ok(acc)
    }

    pub fn dot_quant_quant_f32(
        lc: &dyn QuantCodecPair,
        ql: &[u8],
        sl: &[f32],
        rc: &dyn QuantCodecPair,
        qr: &[u8],
        sr: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let lb = lc.block_bytes();
        let le = lc.block_elements();
        let rb = rc.block_bytes();
        let re = rc.block_elements();
        if lb == 0 || rb == 0 || ql.len() % lb != 0 || qr.len() % rb != 0 {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: lb,
                actual: ql.len(),
            });
        }
        let l_numel = (ql.len() / lb) * le;
        let r_numel = (qr.len() / rb) * re;
        if l_numel != r_numel {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: l_numel,
                actual: r_numel,
            });
        }
        // Stream in tiles of lcm(le, re) up to 256 elements on the stack.
        let mut step = if le >= re { le } else { re };
        while step % le != 0 || step % re != 0 {
            step += if le >= re { le } else { re };
        }
        if step > 256 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: None,
                block_elems: 256,
                actual: step,
            });
        }
        let l_is_nvfp4 = matches!(
            lc.storage_format(),
            StorageFormat::BlockQuantized(QuantScheme::Nvfp4E2M1)
        );
        let r_is_nvfp4 = matches!(
            rc.storage_format(),
            StorageFormat::BlockQuantized(QuantScheme::Nvfp4E2M1)
        );
        let l_blocks_total = l_numel / le;
        let r_blocks_total = r_numel / re;
        let l_spb = if l_is_nvfp4 {
            1
        } else if l_blocks_total > 0 {
            lc.required_scale_f32s(l_numel)? / l_blocks_total
        } else {
            0
        };
        let r_spb = if r_is_nvfp4 {
            1
        } else if r_blocks_total > 0 {
            rc.required_scale_f32s(r_numel)? / r_blocks_total
        } else {
            0
        };

        let mut l_buf = [0.0f32; 256];
        let mut r_buf = [0.0f32; 256];
        let mut acc = 0.0f64;
        let tiles = l_numel / step;
        for t in 0..tiles {
            let e_start = t * step;
            let lb_start = e_start / le;
            let lb_cnt = step / le;
            let rb_start = e_start / re;
            let rb_cnt = step / re;
            for b in 0..lb_cnt {
                let bi = lb_start + b;
                let dst = &mut l_buf[b * le..(b + 1) * le];
                let q = &ql[bi * lb..(bi + 1) * lb];
                if l_is_nvfp4 {
                    lc.decode_to_f32(q, &[sl[bi], sl[l_blocks_total]], dst)?;
                } else {
                    lc.decode_to_f32(q, &sl[bi * l_spb..(bi + 1) * l_spb], dst)?;
                }
            }
            for b in 0..rb_cnt {
                let bi = rb_start + b;
                let dst = &mut r_buf[b * re..(b + 1) * re];
                let q = &qr[bi * rb..(bi + 1) * rb];
                if r_is_nvfp4 {
                    rc.decode_to_f32(q, &[sr[bi], sr[r_blocks_total]], dst)?;
                } else {
                    rc.decode_to_f32(q, &sr[bi * r_spb..(bi + 1) * r_spb], dst)?;
                }
            }
            for i in 0..step {
                acc += (l_buf[i] as f64) * (r_buf[i] as f64);
            }
        }
        Ok(acc as f32)
    }

    pub fn dot_gguf_q8_0_pair(
        lhs: &[GgufQ8_0Block],
        rhs: &[GgufQ8_0Block],
    ) -> Result<f32, QuantCodecError> {
        if lhs.len() != rhs.len() {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: lhs.len(),
                actual: rhs.len(),
            });
        }
        let mut acc = 0.0f32;
        for (a, b) in lhs.iter().zip(rhs.iter()) {
            acc += a.dot_q8_0_i32(b);
        }
        Ok(acc)
    }

    pub fn dot_mx_view_f32(
        view: MicroscalingBlockView<'_>,
        rhs: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let expected = view.num_elements();
        if rhs.len() != expected {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected,
                actual: rhs.len(),
            });
        }
        let mut acc = 0.0f32;
        for b in 0..view.num_blocks {
            match view.scheme {
                QuantScheme::Mxfp4E2M1 => {
                    let d: &[u8; 16] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("16B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp4Codec::dot_f32_block(d, s, r);
                }
                QuantScheme::Nvfp4E2M1 => {
                    let d: &[u8; 8] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("8B");
                    let s = view.e4m3_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let sg = view.secondary_scale.ok_or(QuantCodecError::Microscaling(
                        MicroscalingError::MissingSecondaryScale {
                            scheme: QuantScheme::Nvfp4E2M1,
                        },
                    ))?;
                    let r: &[f32; 16] = rhs[b * 16..(b + 1) * 16].try_into().expect("16");
                    acc += Nvfp4TwoLevelCodec::dot_f32_block(d, s, sg, r);
                }
                QuantScheme::Mxfp6E2M3 => {
                    let d: &[u8; 24] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("24B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp6E2M3Codec::dot_f32_block(d, s, r);
                }
                QuantScheme::Mxfp6E3M2 => {
                    let d: &[u8; 24] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("24B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp6E3M2Codec::dot_f32_block(d, s, r);
                }
                QuantScheme::Mxfp8E4M3 => {
                    let d: &[u8; 32] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("32B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp8E4M3Codec::dot_f32_block(d, s, r);
                }
                QuantScheme::Mxfp8E5M2 => {
                    let d: &[u8; 32] = view
                        .block_data(b)
                        .map_err(QuantCodecError::Microscaling)?
                        .try_into()
                        .expect("32B");
                    let s = view.e8m0_scale(b).map_err(QuantCodecError::Microscaling)?;
                    let r: &[f32; 32] = rhs[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += Mxfp8E5M2Codec::dot_f32_block(d, s, r);
                }
                other => {
                    return Err(QuantCodecError::Microscaling(
                        MicroscalingError::UnsupportedScheme(other),
                    ));
                }
            }
        }
        Ok(acc)
    }

    pub fn dot_mx_view_pair(
        lhs: MicroscalingBlockView<'_>,
        rhs: MicroscalingBlockView<'_>,
    ) -> Result<f32, QuantCodecError> {
        if lhs.num_elements() != rhs.num_elements() {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: lhs.num_elements(),
                actual: rhs.num_elements(),
            });
        }
        // Decode block-wise into 32-element stack scratch (handles 32-elem MX and 16-elem NVFP4).
        let mut l_buf = [0.0f32; 32];
        let mut r_buf = [0.0f32; 32];
        let n_chunks = lhs.num_elements() / 32;
        if lhs.num_elements() % 32 != 0 {
            // Single 16-element NVFP4 pair.
            let mut l16 = [0.0f32; 16];
            let mut r16 = [0.0f32; 16];
            Nvfp4TwoLevelCodec::decode_blocks(lhs, &mut l16)
                .map_err(QuantCodecError::Microscaling)?;
            Nvfp4TwoLevelCodec::decode_blocks(rhs, &mut r16)
                .map_err(QuantCodecError::Microscaling)?;
            let mut acc = 0.0f64;
            for i in 0..16 {
                acc += (l16[i] as f64) * (r16[i] as f64);
            }
            return Ok(acc as f32);
        }
        let mut acc = 0.0f64;
        for c in 0..n_chunks {
            let l_sub = if lhs.scheme == QuantScheme::Nvfp4E2M1 {
                lhs.slice_blocks(c * 2, 2)
            } else {
                lhs.slice_blocks(c, 1)
            }
            .map_err(QuantCodecError::Microscaling)?;
            let r_sub = if rhs.scheme == QuantScheme::Nvfp4E2M1 {
                rhs.slice_blocks(c * 2, 2)
            } else {
                rhs.slice_blocks(c, 1)
            }
            .map_err(QuantCodecError::Microscaling)?;
            decode_mx_view_into(l_sub, &mut l_buf)?;
            decode_mx_view_into(r_sub, &mut r_buf)?;
            for i in 0..32 {
                acc += (l_buf[i] as f64) * (r_buf[i] as f64);
            }
        }
        Ok(acc as f32)
    }

    /// Returns `(signal_energy, noise_energy)` in `f64` (zero `libm::log10` dependency).
    pub fn signal_noise_energy(ref_v: &[f32], rec_v: &[f32]) -> Result<(f64, f64), QuantCodecError> {
        if ref_v.len() != rec_v.len() {
            return Err(QuantCodecError::OutputBufferLenMismatch {
                expected: ref_v.len(),
                actual: rec_v.len(),
            });
        }
        let mut sig = 0.0f64;
        let mut noise = 0.0f64;
        for (&r, &q) in ref_v.iter().zip(rec_v.iter()) {
            let rf = r as f64;
            let diff = rf - (q as f64);
            sig += rf * rf;
            noise += diff * diff;
        }
        Ok((sig, noise))
    }
}

fn decode_mx_view_into(
    view: MicroscalingBlockView<'_>,
    dst: &mut [f32],
) -> Result<(), QuantCodecError> {
    match view.scheme {
        QuantScheme::Mxfp4E2M1 => Mxfp4Codec::decode_blocks(view, dst),
        QuantScheme::Nvfp4E2M1 => Nvfp4TwoLevelCodec::decode_blocks(view, dst),
        QuantScheme::Mxfp6E2M3 => Mxfp6E2M3Codec::decode_blocks(view, dst),
        QuantScheme::Mxfp6E3M2 => Mxfp6E3M2Codec::decode_blocks(view, dst),
        QuantScheme::Mxfp8E4M3 => Mxfp8E4M3Codec::decode_blocks(view, dst),
        QuantScheme::Mxfp8E5M2 => Mxfp8E5M2Codec::decode_blocks(view, dst),
        other => Err(MicroscalingError::UnsupportedScheme(other)),
    }
    .map_err(QuantCodecError::Microscaling)
}

