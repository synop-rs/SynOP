use synop_compute::{ActivationOp, ComputeError, ComputeResult};

use crate::fusion::{FusedMicroOp, FusedRegionIr, FusedRegionKind};
use crate::ir::ValueId;

// ============================================================================
// Class 140: Zero-Pickle Standalone AOT Graph + Weight Container (`SynopModelContainer`)
// ============================================================================

pub(super) const AOT_MAGIC: &[u8; 8] = b"SYNPAOT1";

pub(super) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub(super) fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
pub(super) fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
pub(super) fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub(super) struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    pub(super) fn read_bytes(&mut self, n: usize) -> ComputeResult<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(ComputeError::InvalidArgument("AOT container truncated"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    pub(super) fn read_u8(&mut self) -> ComputeResult<u8> {
        Ok(self.read_bytes(1)?[0])
    }
    pub(super) fn read_u32(&mut self) -> ComputeResult<u32> {
        let arr: [u8; 4] = self
            .read_bytes(4)?
            .try_into()
            .map_err(|_| ComputeError::InvalidArgument("AOT container truncated reading u32"))?;
        Ok(u32::from_le_bytes(arr))
    }
    pub(super) fn read_u64(&mut self) -> ComputeResult<u64> {
        let arr: [u8; 8] = self
            .read_bytes(8)?
            .try_into()
            .map_err(|_| ComputeError::InvalidArgument("AOT container truncated reading u64"))?;
        Ok(u64::from_le_bytes(arr))
    }
    pub(super) fn read_i64(&mut self) -> ComputeResult<i64> {
        let arr: [u8; 8] = self
            .read_bytes(8)?
            .try_into()
            .map_err(|_| ComputeError::InvalidArgument("AOT container truncated reading i64"))?;
        Ok(i64::from_le_bytes(arr))
    }
}

pub(super) fn encode_act(op: ActivationOp) -> u8 {
    match op {
        ActivationOp::Relu => 0,
        ActivationOp::Gelu => 1,
        ActivationOp::Silu => 2,
        ActivationOp::Sigmoid => 3,
        ActivationOp::Tanh => 4,
        _ => 0,
    }
}

pub(super) fn decode_act(tag: u8) -> ActivationOp {
    match tag {
        0 => ActivationOp::Relu,
        1 => ActivationOp::Gelu,
        2 => ActivationOp::Silu,
        3 => ActivationOp::Sigmoid,
        4 => ActivationOp::Tanh,
        _ => ActivationOp::Relu,
    }
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn read_u16(cur: &mut Cursor<'_>) -> ComputeResult<u16> {
    let arr: [u8; 2] = cur
        .read_bytes(2)?
        .try_into()
        .map_err(|_| ComputeError::InvalidArgument("AOT container truncated reading u16"))?;
    Ok(u16::from_le_bytes(arr))
}

pub(super) fn encode_fused_region(out: &mut Vec<u8>, region: &FusedRegionIr) {
    match region.kind {
        FusedRegionKind::Elementwise1D { total_elems } => {
            out.push(0);
            push_u64(out, total_elems as u64);
        }
        FusedRegionKind::Elementwise2D { rows, cols } => {
            out.push(1);
            push_u64(out, rows as u64);
            push_u64(out, cols as u64);
        }
        FusedRegionKind::RowRmsNormFused { rows, cols } => {
            out.push(2);
            push_u64(out, rows as u64);
            push_u64(out, cols as u64);
        }
    }
    push_u32(out, region.external_inputs.len() as u32);
    for (&v, &bc) in region
        .external_inputs
        .iter()
        .zip(region.input_broadcast_last_dim.iter())
    {
        push_u32(out, v.0);
        out.push(if bc { 1 } else { 0 });
    }
    push_u32(out, region.num_outputs as u32);
    push_u16(out, region.num_vregs);
    push_u32(out, region.fused_node_count as u32);
    push_u32(out, region.ops.len() as u32);
    for op in &region.ops {
        match *op {
            FusedMicroOp::LoadInput {
                dst,
                in_idx,
                broadcast_last_dim,
            } => {
                out.push(0);
                push_u16(out, dst);
                push_u16(out, in_idx);
                out.push(if broadcast_last_dim { 1 } else { 0 });
            }
            FusedMicroOp::ConstF32 { dst, bits } => {
                out.push(1);
                push_u16(out, dst);
                push_u32(out, bits);
            }
            FusedMicroOp::Add { dst, a, b } => {
                out.push(2);
                push_u16(out, dst);
                push_u16(out, a);
                push_u16(out, b);
            }
            FusedMicroOp::Sub { dst, a, b } => {
                out.push(3);
                push_u16(out, dst);
                push_u16(out, a);
                push_u16(out, b);
            }
            FusedMicroOp::Mul { dst, a, b } => {
                out.push(4);
                push_u16(out, dst);
                push_u16(out, a);
                push_u16(out, b);
            }
            FusedMicroOp::Div { dst, a, b } => {
                out.push(5);
                push_u16(out, dst);
                push_u16(out, a);
                push_u16(out, b);
            }
            FusedMicroOp::Fma { dst, a, b, c } => {
                out.push(6);
                push_u16(out, dst);
                push_u16(out, a);
                push_u16(out, b);
                push_u16(out, c);
            }
            FusedMicroOp::Neg { dst, x } => {
                out.push(7);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Abs { dst, x } => {
                out.push(8);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Sqrt { dst, x } => {
                out.push(9);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                out.push(10);
                push_u16(out, dst);
                push_u16(out, x);
                push_u32(out, eps_bits);
            }
            FusedMicroOp::Exp { dst, x } => {
                out.push(11);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Tanh { dst, x } => {
                out.push(12);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Sigmoid { dst, x } => {
                out.push(13);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Relu { dst, x } => {
                out.push(14);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Silu { dst, x } => {
                out.push(15);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Gelu { dst, x } => {
                out.push(16);
                push_u16(out, dst);
                push_u16(out, x);
            }
            FusedMicroOp::Softcap { dst, x, cap_bits } => {
                out.push(17);
                push_u16(out, dst);
                push_u16(out, x);
                push_u32(out, cap_bits);
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                out.push(18);
                push_u16(out, dst);
                push_u16(out, x);
                push_u32(out, min_bits);
                push_u32(out, max_bits);
            }
            FusedMicroOp::ActBwd { dst, dy, x, op_tag } => {
                out.push(19);
                push_u16(out, dst);
                push_u16(out, dy);
                push_u16(out, x);
                out.push(op_tag);
            }
            FusedMicroOp::RowRmsRstd { dst, x, eps_bits } => {
                out.push(20);
                push_u16(out, dst);
                push_u16(out, x);
                push_u32(out, eps_bits);
            }
            FusedMicroOp::StoreOutput { out_idx, src } => {
                out.push(21);
                push_u16(out, out_idx);
                push_u16(out, src);
            }
        }
    }
}

pub(super) fn decode_fused_region(cur: &mut Cursor<'_>) -> ComputeResult<FusedRegionIr> {
    let kind = match cur.read_u8()? {
        0 => FusedRegionKind::Elementwise1D {
            total_elems: cur.read_u64()? as usize,
        },
        1 => FusedRegionKind::Elementwise2D {
            rows: cur.read_u64()? as usize,
            cols: cur.read_u64()? as usize,
        },
        2 => FusedRegionKind::RowRmsNormFused {
            rows: cur.read_u64()? as usize,
            cols: cur.read_u64()? as usize,
        },
        _ => return Err(ComputeError::InvalidArgument("unknown FusedRegionKind tag")),
    };
    let n_in = cur.read_u32()? as usize;
    let mut external_inputs = Vec::with_capacity(n_in);
    let mut input_broadcast_last_dim = Vec::with_capacity(n_in);
    for _ in 0..n_in {
        external_inputs.push(ValueId(cur.read_u32()?));
        input_broadcast_last_dim.push(cur.read_u8()? != 0);
    }
    let num_outputs = cur.read_u32()? as usize;
    let num_vregs = read_u16(cur)?;
    let fused_node_count = cur.read_u32()? as usize;
    let n_ops = cur.read_u32()? as usize;
    let mut ops = Vec::with_capacity(n_ops);
    for _ in 0..n_ops {
        let op = match cur.read_u8()? {
            0 => FusedMicroOp::LoadInput {
                dst: read_u16(cur)?,
                in_idx: read_u16(cur)?,
                broadcast_last_dim: cur.read_u8()? != 0,
            },
            1 => FusedMicroOp::ConstF32 {
                dst: read_u16(cur)?,
                bits: cur.read_u32()?,
            },
            2 => FusedMicroOp::Add {
                dst: read_u16(cur)?,
                a: read_u16(cur)?,
                b: read_u16(cur)?,
            },
            3 => FusedMicroOp::Sub {
                dst: read_u16(cur)?,
                a: read_u16(cur)?,
                b: read_u16(cur)?,
            },
            4 => FusedMicroOp::Mul {
                dst: read_u16(cur)?,
                a: read_u16(cur)?,
                b: read_u16(cur)?,
            },
            5 => FusedMicroOp::Div {
                dst: read_u16(cur)?,
                a: read_u16(cur)?,
                b: read_u16(cur)?,
            },
            6 => FusedMicroOp::Fma {
                dst: read_u16(cur)?,
                a: read_u16(cur)?,
                b: read_u16(cur)?,
                c: read_u16(cur)?,
            },
            7 => FusedMicroOp::Neg {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            8 => FusedMicroOp::Abs {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            9 => FusedMicroOp::Sqrt {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            10 => FusedMicroOp::Rsqrt {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
                eps_bits: cur.read_u32()?,
            },
            11 => FusedMicroOp::Exp {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            12 => FusedMicroOp::Tanh {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            13 => FusedMicroOp::Sigmoid {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            14 => FusedMicroOp::Relu {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            15 => FusedMicroOp::Silu {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            16 => FusedMicroOp::Gelu {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
            },
            17 => FusedMicroOp::Softcap {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
                cap_bits: cur.read_u32()?,
            },
            18 => FusedMicroOp::Clamp {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
                min_bits: cur.read_u32()?,
                max_bits: cur.read_u32()?,
            },
            19 => FusedMicroOp::ActBwd {
                dst: read_u16(cur)?,
                dy: read_u16(cur)?,
                x: read_u16(cur)?,
                op_tag: cur.read_u8()?,
            },
            20 => FusedMicroOp::RowRmsRstd {
                dst: read_u16(cur)?,
                x: read_u16(cur)?,
                eps_bits: cur.read_u32()?,
            },
            21 => FusedMicroOp::StoreOutput {
                out_idx: read_u16(cur)?,
                src: read_u16(cur)?,
            },
            _ => return Err(ComputeError::InvalidArgument("unknown FusedMicroOp tag")),
        };
        ops.push(op);
    }
    Ok(FusedRegionIr {
        kind,
        external_inputs,
        input_broadcast_last_dim,
        num_outputs,
        num_vregs,
        ops,
        fused_node_count,
    })
}
