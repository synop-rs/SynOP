use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::{
    CompactFloatSpec, CustomQuantId, QuantBlockRegistry, ScalarDType, StorageFormat,
    SynopStorageFormatTag,
};

use crate::ir::{IrGraph, IrNode, IrOp, NodeId, ValueId, ValueMeta};

use super::aot_codec::{
    AOT_MAGIC, Cursor, decode_act, decode_fused_region, encode_act, encode_fused_region, fnv1a_64,
    push_i64, push_u32, push_u64,
};

/// Class `140` Zero-Pickle Standalone AOT Container: serializes an optimized [`IrGraph`] +
/// all parameter weights into a self-verifying binary blob (`SYNPAOT1` + 64-bit integrity digest)
/// and reloads it onto ANY target device (CPU or NVIDIA RTX 6000 Ada GPU)!
pub struct SynopModelContainer;

impl SynopModelContainer {
    pub fn save_bytes(graph: &IrGraph, ctx: &ComputeContext) -> ComputeResult<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(AOT_MAGIC);
        push_u32(&mut out, 2); // format version 2: full Layer 0 StorageFormat + split quant scales

        // 1. Values
        push_u32(&mut out, graph.values.len() as u32);
        for v in &graph.values {
            push_u32(&mut out, v.dims.len() as u32);
            for &d in &v.dims {
                push_i64(&mut out, d);
            }
            out.push(v.dtype as u8);
            push_u64(&mut out, v.numel as u64);
            push_u32(&mut out, v.producer.map(|p| p.0 + 1).unwrap_or(0));
        }

        // 2. Nodes
        push_u32(&mut out, graph.nodes.len() as u32);
        for n in &graph.nodes {
            push_u32(&mut out, n.id.0);
            out.push(if n.alive { 1 } else { 0 });
            push_u32(&mut out, n.checkpoint_group.map(|g| g + 1).unwrap_or(0));
            push_u32(&mut out, n.remat_epoch);
            push_u32(&mut out, n.outputs.len() as u32);
            for &o in &n.outputs {
                push_u32(&mut out, o.0);
            }
            match &n.op {
                IrOp::Input { slot } => {
                    out.push(1);
                    push_u32(&mut out, *slot as u32);
                }
                IrOp::Param { param_idx, name } => {
                    out.push(2);
                    push_u32(&mut out, *param_idx as u32);
                    push_u32(&mut out, name.len() as u32);
                    out.extend_from_slice(name.as_bytes());
                }
                IrOp::Add { a, b } => {
                    out.push(3);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                }
                IrOp::Sub { a, b } => {
                    out.push(4);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                }
                IrOp::Mul { a, b } => {
                    out.push(5);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                }
                IrOp::Scale { x, factor_bits } => {
                    out.push(6);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, *factor_bits);
                }
                IrOp::Activation { x, op } => {
                    out.push(7);
                    push_u32(&mut out, x.0);
                    out.push(encode_act(*op));
                }
                IrOp::MatMul {
                    a,
                    b,
                    transpose_a,
                    transpose_b,
                } => {
                    out.push(8);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                    out.push(if *transpose_a { 1 } else { 0 });
                    out.push(if *transpose_b { 1 } else { 0 });
                }
                IrOp::AddBias { x, bias, axis } => {
                    out.push(9);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, bias.0);
                    push_u32(&mut out, *axis as u32);
                }
                IrOp::FusedBiasAct { x, bias, axis, op } => {
                    out.push(10);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, bias.0);
                    push_u32(&mut out, *axis as u32);
                    out.push(encode_act(*op));
                }
                IrOp::RmsNorm { x, w, eps_bits } => {
                    out.push(11);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, w.0);
                    push_u32(&mut out, *eps_bits);
                }
                IrOp::FusedAddRmsNorm { a, b, w, eps_bits } => {
                    out.push(12);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                    push_u32(&mut out, w.0);
                    push_u32(&mut out, *eps_bits);
                }
                IrOp::SwiGlu { gate, up } => {
                    out.push(13);
                    push_u32(&mut out, gate.0);
                    push_u32(&mut out, up.0);
                }
                IrOp::Embedding { table, ids } => {
                    out.push(14);
                    push_u32(&mut out, table.0);
                    push_u32(&mut out, ids.0);
                }
                IrOp::Rope {
                    x,
                    num_heads,
                    head_dim,
                    theta_bits,
                } => {
                    out.push(15);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, *num_heads as u32);
                    push_u32(&mut out, *head_dim as u32);
                    push_u32(&mut out, *theta_bits);
                }
                IrOp::CausalSdpa {
                    q,
                    k,
                    v,
                    num_heads,
                    head_dim,
                } => {
                    out.push(16);
                    push_u32(&mut out, q.0);
                    push_u32(&mut out, k.0);
                    push_u32(&mut out, v.0);
                    push_u32(&mut out, *num_heads as u32);
                    push_u32(&mut out, *head_dim as u32);
                }
                IrOp::MseLossGrad { pred, target } => {
                    out.push(17);
                    push_u32(&mut out, pred.0);
                    push_u32(&mut out, target.0);
                }
                IrOp::CrossEntropyLossGrad { logits, targets } => {
                    out.push(18);
                    push_u32(&mut out, logits.0);
                    push_u32(&mut out, targets.0);
                }
                IrOp::Div { a, b } => {
                    out.push(19);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                }
                IrOp::AddConst { x, val_bits } => {
                    out.push(20);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, *val_bits);
                }
                IrOp::MulAdd { a, b, c } => {
                    out.push(21);
                    push_u32(&mut out, a.0);
                    push_u32(&mut out, b.0);
                    push_u32(&mut out, c.0);
                }
                IrOp::Neg { x } => {
                    out.push(22);
                    push_u32(&mut out, x.0);
                }
                IrOp::Abs { x } => {
                    out.push(23);
                    push_u32(&mut out, x.0);
                }
                IrOp::Sqrt { x } => {
                    out.push(24);
                    push_u32(&mut out, x.0);
                }
                IrOp::Rsqrt { x, eps_bits } => {
                    out.push(25);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, *eps_bits);
                }
                IrOp::Exp { x } => {
                    out.push(26);
                    push_u32(&mut out, x.0);
                }
                IrOp::Softcap { x, cap_bits } => {
                    out.push(27);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, *cap_bits);
                }
                IrOp::Clamp {
                    x,
                    min_bits,
                    max_bits,
                } => {
                    out.push(28);
                    push_u32(&mut out, x.0);
                    push_u32(&mut out, *min_bits);
                    push_u32(&mut out, *max_bits);
                }
                IrOp::GatedResidualMix { h, f_x, gate_raw } => {
                    out.push(29);
                    push_u32(&mut out, h.0);
                    push_u32(&mut out, f_x.0);
                    push_u32(&mut out, gate_raw.0);
                }
                IrOp::FusedRegion { region } => {
                    out.push(30);
                    encode_fused_region(&mut out, region);
                }
                _ => {
                    return Err(ComputeError::InvalidArgument(
                        "SynopModelContainer::save_bytes unsupported IrOp variant",
                    ));
                }
            }
        }

        // 3. Inputs & Outputs
        push_u32(&mut out, graph.inputs.len() as u32);
        for &i in &graph.inputs {
            push_u32(&mut out, i.0);
        }
        push_u32(&mut out, graph.outputs.len() as u32);
        for &o in &graph.outputs {
            push_u32(&mut out, o.0);
        }

        // 4. Embedded Param Tensors (raw bytes)
        push_u32(&mut out, graph.params.len() as u32);
        for p in &graph.params {
            let r = p.rank();
            push_u32(&mut out, r as u32);
            for d in &p.dims()[..r] {
                push_i64(&mut out, *d as i64);
            }
            let fmt = p.storage_format();
            push_u32(&mut out, fmt.abi_tag().raw());
            let fmt_payload: u32 = match fmt {
                StorageFormat::Dense(dt) => dt as u32,
                StorageFormat::BlockQuantized(scheme) => scheme as u32,
                StorageFormat::BitPacked1 => 0,
                StorageFormat::CustomFloat(spec) | StorageFormat::PackedSubByte(spec) => spec.raw(),
                StorageFormat::CustomQuant(id) => id.raw() as u32,
            };
            push_u32(&mut out, fmt_payload);
            let raw = p.to_raw_bytes(ctx)?;
            push_u64(&mut out, raw.len() as u64);
            out.extend_from_slice(&raw);
            let scales = p.quant_scales_to_vec(ctx)?;
            push_u32(&mut out, scales.len() as u32);
            for s in scales {
                push_u32(&mut out, s.to_bits());
            }
            if let Some(ts) = p.quant_tensor_scale() {
                out.push(1);
                push_u32(&mut out, ts.to_bits());
            } else {
                out.push(0);
            }
        }

        // 5. Trailing 64-bit integrity checksum
        let checksum = fnv1a_64(&out);
        push_u64(&mut out, checksum);
        Ok(out)
    }

    pub fn load_bytes(bytes: &[u8], target_ctx: &ComputeContext) -> ComputeResult<IrGraph> {
        if bytes.len() < 16 {
            return Err(ComputeError::InvalidArgument("AOT container too small"));
        }
        let payload = &bytes[..bytes.len() - 8];
        let sum_bytes: [u8; 8] = bytes
            .get(bytes.len() - 8..)
            .and_then(|s| s.try_into().ok())
            .ok_or(ComputeError::InvalidArgument("AOT container checksum truncated"))?;
        let expected_sum = u64::from_le_bytes(sum_bytes);
        if fnv1a_64(payload) != expected_sum {
            return Err(ComputeError::InvalidArgument("AOT container checksum mismatch"));
        }
        let mut cur = Cursor::new(payload);
        if cur.read_bytes(8)? != AOT_MAGIC {
            return Err(ComputeError::InvalidArgument("invalid AOT container magic"));
        }
        let ver = cur.read_u32()?;
        if ver != 1 && ver != 2 {
            return Err(ComputeError::InvalidArgument("unsupported AOT container version"));
        }

        let n_vals = cur.read_u32()? as usize;
        let mut values = Vec::with_capacity(n_vals);
        for _ in 0..n_vals {
            let r = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(r);
            for _ in 0..r {
                dims.push(cur.read_i64()?);
            }
            let dt_raw = cur.read_u8()?;
            let dt = ScalarDType::ALL
                .iter()
                .copied()
                .find(|&d| d as u8 == dt_raw)
                .ok_or(ComputeError::InvalidArgument("invalid ScalarDType in AOT"))?;
            let numel = cur.read_u64()? as usize;
            let prod_raw = cur.read_u32()?;
            let producer = if prod_raw == 0 {
                None
            } else {
                Some(NodeId(prod_raw - 1))
            };
            values.push(ValueMeta {
                dims,
                dtype: dt,
                numel,
                producer,
            });
        }

        let n_nodes = cur.read_u32()? as usize;
        let mut nodes = Vec::with_capacity(n_nodes);
        for _ in 0..n_nodes {
            let id = NodeId(cur.read_u32()?);
            let alive = cur.read_u8()? != 0;
            let cg_raw = cur.read_u32()?;
            let checkpoint_group = if cg_raw == 0 { None } else { Some(cg_raw - 1) };
            let remat_epoch = cur.read_u32()?;
            let n_outs = cur.read_u32()? as usize;
            let mut outputs = Vec::with_capacity(n_outs);
            for _ in 0..n_outs {
                outputs.push(ValueId(cur.read_u32()?));
            }
            let op_tag = cur.read_u8()?;
            let op = match op_tag {
                1 => IrOp::Input {
                    slot: cur.read_u32()? as usize,
                },
                2 => {
                    let param_idx = cur.read_u32()? as usize;
                    let slen = cur.read_u32()? as usize;
                    let name = core::str::from_utf8(cur.read_bytes(slen)?)
                        .map_err(|_| ComputeError::InvalidArgument("invalid UTF-8 param name"))?
                        .to_string();
                    IrOp::Param { param_idx, name }
                }
                3 => IrOp::Add {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                },
                4 => IrOp::Sub {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                },
                5 => IrOp::Mul {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                },
                6 => IrOp::Scale {
                    x: ValueId(cur.read_u32()?),
                    factor_bits: cur.read_u32()?,
                },
                7 => IrOp::Activation {
                    x: ValueId(cur.read_u32()?),
                    op: decode_act(cur.read_u8()?),
                },
                8 => IrOp::MatMul {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                    transpose_a: cur.read_u8()? != 0,
                    transpose_b: cur.read_u8()? != 0,
                },
                9 => IrOp::AddBias {
                    x: ValueId(cur.read_u32()?),
                    bias: ValueId(cur.read_u32()?),
                    axis: cur.read_u32()? as usize,
                },
                10 => IrOp::FusedBiasAct {
                    x: ValueId(cur.read_u32()?),
                    bias: ValueId(cur.read_u32()?),
                    axis: cur.read_u32()? as usize,
                    op: decode_act(cur.read_u8()?),
                },
                11 => IrOp::RmsNorm {
                    x: ValueId(cur.read_u32()?),
                    w: ValueId(cur.read_u32()?),
                    eps_bits: cur.read_u32()?,
                },
                12 => IrOp::FusedAddRmsNorm {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                    w: ValueId(cur.read_u32()?),
                    eps_bits: cur.read_u32()?,
                },
                13 => IrOp::SwiGlu {
                    gate: ValueId(cur.read_u32()?),
                    up: ValueId(cur.read_u32()?),
                },
                14 => IrOp::Embedding {
                    table: ValueId(cur.read_u32()?),
                    ids: ValueId(cur.read_u32()?),
                },
                15 => IrOp::Rope {
                    x: ValueId(cur.read_u32()?),
                    num_heads: cur.read_u32()? as usize,
                    head_dim: cur.read_u32()? as usize,
                    theta_bits: cur.read_u32()?,
                },
                16 => IrOp::CausalSdpa {
                    q: ValueId(cur.read_u32()?),
                    k: ValueId(cur.read_u32()?),
                    v: ValueId(cur.read_u32()?),
                    num_heads: cur.read_u32()? as usize,
                    head_dim: cur.read_u32()? as usize,
                },
                17 => IrOp::MseLossGrad {
                    pred: ValueId(cur.read_u32()?),
                    target: ValueId(cur.read_u32()?),
                },
                18 => IrOp::CrossEntropyLossGrad {
                    logits: ValueId(cur.read_u32()?),
                    targets: ValueId(cur.read_u32()?),
                },
                19 => IrOp::Div {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                },
                20 => IrOp::AddConst {
                    x: ValueId(cur.read_u32()?),
                    val_bits: cur.read_u32()?,
                },
                21 => IrOp::MulAdd {
                    a: ValueId(cur.read_u32()?),
                    b: ValueId(cur.read_u32()?),
                    c: ValueId(cur.read_u32()?),
                },
                22 => IrOp::Neg {
                    x: ValueId(cur.read_u32()?),
                },
                23 => IrOp::Abs {
                    x: ValueId(cur.read_u32()?),
                },
                24 => IrOp::Sqrt {
                    x: ValueId(cur.read_u32()?),
                },
                25 => IrOp::Rsqrt {
                    x: ValueId(cur.read_u32()?),
                    eps_bits: cur.read_u32()?,
                },
                26 => IrOp::Exp {
                    x: ValueId(cur.read_u32()?),
                },
                27 => IrOp::Softcap {
                    x: ValueId(cur.read_u32()?),
                    cap_bits: cur.read_u32()?,
                },
                28 => IrOp::Clamp {
                    x: ValueId(cur.read_u32()?),
                    min_bits: cur.read_u32()?,
                    max_bits: cur.read_u32()?,
                },
                29 => IrOp::GatedResidualMix {
                    h: ValueId(cur.read_u32()?),
                    f_x: ValueId(cur.read_u32()?),
                    gate_raw: ValueId(cur.read_u32()?),
                },
                30 => IrOp::FusedRegion {
                    region: Box::new(decode_fused_region(&mut cur)?),
                },
                _ => return Err(ComputeError::InvalidArgument("unknown AOT op tag")),
            };
            nodes.push(IrNode {
                id,
                op,
                outputs,
                alive,
                checkpoint_group,
                remat_epoch,
            });
        }

        let n_in = cur.read_u32()? as usize;
        let mut inputs = Vec::with_capacity(n_in);
        for _ in 0..n_in {
            inputs.push(ValueId(cur.read_u32()?));
        }
        let n_out = cur.read_u32()? as usize;
        let mut outputs = Vec::with_capacity(n_out);
        for _ in 0..n_out {
            outputs.push(ValueId(cur.read_u32()?));
        }

        let n_params = cur.read_u32()? as usize;
        let mut params = Vec::with_capacity(n_params);
        for _ in 0..n_params {
            let r = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(r);
            for _ in 0..r {
                dims.push(cur.read_i64()?);
            }
            if ver == 1 {
                let dt_raw = cur.read_u8()?;
                let dt = ScalarDType::ALL
                    .iter()
                    .copied()
                    .find(|&d| d as u8 == dt_raw)
                    .ok_or(ComputeError::InvalidArgument("invalid param ScalarDType in AOT"))?;
                let blen = cur.read_u64()? as usize;
                let raw = cur.read_bytes(blen)?;
                params.push(DenseTensor::from_raw_bytes(
                    target_ctx,
                    &dims,
                    StorageFormat::Dense(dt),
                    raw,
                )?);
            } else {
                let fmt_tag = cur.read_u32()?;
                let fmt_payload = cur.read_u32()?;
                let fmt = match fmt_tag {
                    SynopStorageFormatTag::DENSE => {
                        let dt = ScalarDType::ALL
                            .iter()
                            .copied()
                            .find(|&d| d as u32 == fmt_payload)
                            .ok_or(ComputeError::InvalidArgument("invalid Dense ScalarDType in AOT v2"))?;
                        StorageFormat::Dense(dt)
                    }
                    SynopStorageFormatTag::BLOCK_QUANTIZED => {
                        let scheme = QuantBlockRegistry::ALL_SCHEMES
                            .iter()
                            .copied()
                            .find(|&s| s as u32 == fmt_payload)
                            .ok_or(ComputeError::InvalidArgument("invalid QuantScheme in AOT v2"))?;
                        StorageFormat::BlockQuantized(scheme)
                    }
                    SynopStorageFormatTag::BIT_PACKED1 => StorageFormat::BitPacked1,
                    SynopStorageFormatTag::CUSTOM_FLOAT => {
                        let spec = CompactFloatSpec::try_from_raw(fmt_payload)
                            .map_err(|_| ComputeError::InvalidArgument("invalid CustomFloat in AOT v2"))?;
                        StorageFormat::CustomFloat(spec)
                    }
                    SynopStorageFormatTag::PACKED_SUBBYTE => {
                        let spec = CompactFloatSpec::try_from_raw(fmt_payload)
                            .map_err(|_| ComputeError::InvalidArgument("invalid PackedSubByte in AOT v2"))?;
                        StorageFormat::PackedSubByte(spec)
                    }
                    SynopStorageFormatTag::CUSTOM_QUANT => {
                        let id = CustomQuantId::from_raw(fmt_payload as u16)
                            .map_err(|_| ComputeError::InvalidArgument("invalid CustomQuantId in AOT v2"))?;
                        StorageFormat::CustomQuant(id)
                    }
                    _ => return Err(ComputeError::InvalidArgument("unknown StorageFormat tag in AOT v2")),
                };
                let blen = cur.read_u64()? as usize;
                let raw = cur.read_bytes(blen)?;
                let n_scales = cur.read_u32()? as usize;
                let mut scales = Vec::with_capacity(n_scales);
                for _ in 0..n_scales {
                    scales.push(f32::from_bits(cur.read_u32()?));
                }
                let has_ts = cur.read_u8()? != 0;
                let tensor_scale = if has_ts {
                    Some(f32::from_bits(cur.read_u32()?))
                } else {
                    None
                };
                params.push(DenseTensor::from_raw_bytes_with_scales(
                    target_ctx,
                    &dims,
                    fmt,
                    raw,
                    &scales,
                    tensor_scale,
                )?);
            }
        }

        Ok(IrGraph {
            values,
            nodes,
            inputs,
            outputs,
            params,
        })
    }
}
