//! Static Graph-Level Reverse-Mode Automatic Differentiation & Activation Rematerialization
//! (Gradient Checkpointing) Pass.
//!
//! Transforms a forward SSA [`IrGraph`] into a joint forward + (optional rematerialization) +
//! backward SSA [`IrGraph`] that can be optimized (`DCE -> CSE -> Fusion`), statically memory-
//! planned, and captured in full into a single `CUgraphExec`!

use std::collections::{HashMap, HashSet};

use synop_compute::{ComputeError, ComputeResult};
use synop_dtype::ScalarDType;

use crate::ir::{IrGraph, IrOp, ValueId};

/// Result of differentiating a forward [`IrGraph`] w.r.t. a scalar MSE loss.
pub struct GradGraphResult {
    /// Joint forward + (optional rematerialization) + backward SSA graph.
    /// Outputs layout: `[loss_scalar, param_grad_0, ..., param_grad_{P-1}, input_grad_0, ...]`.
    pub graph: IrGraph,
    /// Output index of the scalar MSE loss (`[1]`).
    pub loss_output_idx: usize,
    /// `(param_index, param_name, output_idx)` for every trainable parameter that received a gradient.
    pub param_grad_outputs: Vec<(usize, String, usize)>,
    /// `(input_slot, output_idx)` for every graph input that received a gradient.
    pub input_grad_outputs: Vec<(usize, usize)>,
    /// Number of forward nodes rematerialized due to gradient checkpointing (`0` when disabled).
    pub rematerialized_nodes: usize,
}

fn accum_grad(
    joint: &mut IrGraph,
    grad_map: &mut HashMap<ValueId, ValueId>,
    target: ValueId,
    incoming: ValueId,
) -> ComputeResult<()> {
    if let Some(&existing) = grad_map.get(&target) {
        let meta = joint.values[target.0 as usize].clone();
        let summed = joint.push_node(
            IrOp::Add {
                a: existing,
                b: incoming,
            },
            &[(meta.dims, meta.dtype)],
            None,
            0,
        )?[0];
        grad_map.insert(target, summed);
    } else {
        grad_map.insert(target, incoming);
    }
    Ok(())
}

/// Builds a joint static forward + backward SSA graph for `MSE(pred_val, target_val)`.
///
/// - When `enable_checkpointing == false`: backward nodes reference original forward activations.
/// - When `enable_checkpointing == true`: for every checkpoint group `g` tagged in `fwd`,
///   interior activations are NOT kept alive across forward; instead, right before segment `g`'s
///   backward pass begins, the pass clones segment `g`'s forward nodes into `remat_epoch = g + 1`
///   from saved boundary inputs, allowing `MemoryPlanner` to reuse slots across layers!
pub fn build_mse_backward_graph(
    fwd: &IrGraph,
    pred_val: ValueId,
    target_val: ValueId,
    enable_checkpointing: bool,
) -> ComputeResult<GradGraphResult> {
    build_backward_graph_inner(fwd, pred_val, target_val, false, enable_checkpointing)
}

/// Builds a joint static forward + (optional checkpointing) + backward SSA graph for
/// `CrossEntropy(logits[S, V], targets U32[S])` — enables full LLM training inside `CUgraphExec`!
pub fn build_ce_backward_graph(
    fwd: &IrGraph,
    logits_val: ValueId,
    targets_val: ValueId,
    enable_checkpointing: bool,
) -> ComputeResult<GradGraphResult> {
    build_backward_graph_inner(fwd, logits_val, targets_val, true, enable_checkpointing)
}

fn build_backward_graph_inner(
    fwd: &IrGraph,
    pred_val: ValueId,
    target_val: ValueId,
    is_ce: bool,
    enable_checkpointing: bool,
) -> ComputeResult<GradGraphResult> {
    let mut joint = fwd.clone();
    let fwd_node_count = joint.nodes.len();

    // Collect forward nodes belonging to each checkpoint group (in forward topological order).
    let mut group_nodes: HashMap<u32, Vec<usize>> = HashMap::new();
    if enable_checkpointing {
        for (idx, node) in joint.nodes.iter().take(fwd_node_count).enumerate() {
            if node.alive {
                if let Some(g) = node.checkpoint_group {
                    group_nodes.entry(g).or_default().push(idx);
                }
            }
        }
    }

    // 1. Emit scalar loss + initial upstream gradient node.
    let pred_meta = joint.values[pred_val.0 as usize].clone();
    let loss_op = if is_ce {
        IrOp::CrossEntropyLossGrad {
            logits: pred_val,
            targets: target_val,
        }
    } else {
        IrOp::MseLossGrad {
            pred: pred_val,
            target: target_val,
        }
    };
    let loss_outs = joint.push_node(
        loss_op,
        &[
            (vec![1], ScalarDType::F32),
            (pred_meta.dims.clone(), pred_meta.dtype),
        ],
        None,
        0,
    )?;
    let loss_val = loss_outs[0];
    let dpred_val = loss_outs[1];

    let mut grad_map: HashMap<ValueId, ValueId> = HashMap::new();
    grad_map.insert(pred_val, dpred_val);

    let mut rematted_groups: HashSet<u32> = HashSet::new();
    let mut val_remat_map: HashMap<ValueId, ValueId> = HashMap::new();
    let mut rematerialized_nodes = 0usize;

    // Helper: if inside a checkpointed group `g`, resolve forward values through `val_remat_map`
    // so backward NEVER keeps original forward interior activations alive!
    let resolve_fwd = |v: ValueId, remat: &HashMap<ValueId, ValueId>| -> ValueId {
        remat.get(&v).copied().unwrap_or(v)
    };

    // 2. Reverse topological sweep over original forward nodes.
    for idx in (0..fwd_node_count).rev() {
        let node = joint.nodes[idx].clone();
        if !node.alive || node.op.is_source() {
            continue;
        }

        // Check if any output of this node has an incoming gradient.
        let has_any_grad = node.outputs.iter().any(|ov| grad_map.contains_key(ov));
        if !has_any_grad {
            continue;
        }

        // If entering a checkpointed segment `g` for the first time during backward,
        // rematerialize all forward nodes of group `g` right here from boundary inputs!
        if enable_checkpointing {
            if let Some(g) = node.checkpoint_group {
                if rematted_groups.insert(g) {
                    if let Some(indices) = group_nodes.get(&g) {
                        let epoch = g + 1;
                        let mut local_map: HashMap<ValueId, ValueId> = HashMap::new();
                        for &fn_idx in indices {
                            let fn_node = joint.nodes[fn_idx].clone();
                            let mut cloned_op = fn_node.op.clone();
                            // Remap inputs produced within this checkpoint group to the newly
                            // rematerialized values; boundary inputs stay as original ValueIds.
                            let full_map: Vec<ValueId> = (0..joint.values.len())
                                .map(|vi| {
                                    let vid = ValueId(vi as u32);
                                    local_map.get(&vid).copied().unwrap_or(vid)
                                })
                                .collect();
                            cloned_op.remap_inputs(&full_map);
                            let out_specs: Vec<(Vec<i64>, ScalarDType)> = fn_node
                                .outputs
                                .iter()
                                .map(|&ov| {
                                    let m = &joint.values[ov.0 as usize];
                                    (m.dims.clone(), m.dtype)
                                })
                                .collect();
                            let new_outs = joint.push_node(cloned_op, &out_specs, None, epoch)?;
                            for (&orig_v, &new_v) in fn_node.outputs.iter().zip(new_outs.iter()) {
                                local_map.insert(orig_v, new_v);
                                val_remat_map.insert(orig_v, new_v);
                            }
                            rematerialized_nodes += 1;
                        }
                    }
                }
            }
        }

        // Emit exact static VJP nodes for `node.op`.
        match node.op {
            IrOp::Input { .. }
            | IrOp::Param { .. }
            | IrOp::ActivationBwd { .. }
            | IrOp::RmsNormBwd { .. }
            | IrOp::BiasBwd { .. }
            | IrOp::SwiGluBwd { .. }
            | IrOp::MseLossGrad { .. }
            | IrOp::CrossEntropyLossGrad { .. }
            | IrOp::EmbeddingBwd { .. }
            | IrOp::RopeBwd { .. }
            | IrOp::CausalSdpaBwd { .. } => {}

            IrOp::Embedding { table, ids } => {
                let dy = grad_map[&node.outputs[0]];
                let mt = joint.values[table.0 as usize].clone();
                let vocab = mt.dims[0] as usize;
                let dt = joint.push_node(
                    IrOp::EmbeddingBwd { dy, ids, vocab },
                    &[(mt.dims, mt.dtype)],
                    None,
                    0,
                )?[0];
                accum_grad(&mut joint, &mut grad_map, table, dt)?;
            }

            IrOp::Rope { x, num_heads, head_dim, theta_bits } => {
                let dy = grad_map[&node.outputs[0]];
                let mx = joint.values[x.0 as usize].clone();
                let dx = joint.push_node(
                    IrOp::RopeBwd { dy, num_heads, head_dim, theta_bits },
                    &[(mx.dims, mx.dtype)],
                    None,
                    0,
                )?[0];
                accum_grad(&mut joint, &mut grad_map, x, dx)?;
            }

            IrOp::CausalSdpa { q, k, v, num_heads, head_dim } => {
                let dy = grad_map[&node.outputs[0]];
                let qf = resolve_fwd(q, &val_remat_map);
                let kf = resolve_fwd(k, &val_remat_map);
                let vf = resolve_fwd(v, &val_remat_map);
                let of = resolve_fwd(node.outputs[0], &val_remat_map);
                let mq = joint.values[q.0 as usize].clone();
                let outs = joint.push_node(
                    IrOp::CausalSdpaBwd {
                        dy,
                        q: qf,
                        k: kf,
                        v: vf,
                        o: of,
                        num_heads,
                        head_dim,
                    },
                    &[
                        (mq.dims.clone(), mq.dtype),
                        (mq.dims.clone(), mq.dtype),
                        (mq.dims, mq.dtype),
                    ],
                    None,
                    0,
                )?;
                accum_grad(&mut joint, &mut grad_map, q, outs[0])?;
                accum_grad(&mut joint, &mut grad_map, k, outs[1])?;
                accum_grad(&mut joint, &mut grad_map, v, outs[2])?;
            }

            IrOp::Add { a, b } => {
                let dy = grad_map[&node.outputs[0]];
                accum_grad(&mut joint, &mut grad_map, a, dy)?;
                accum_grad(&mut joint, &mut grad_map, b, dy)?;
            }

            IrOp::Sub { a, b } => {
                let dy = grad_map[&node.outputs[0]];
                accum_grad(&mut joint, &mut grad_map, a, dy)?;
                let mb = joint.values[b.0 as usize].clone();
                let neg_dy = joint.push_node(
                    IrOp::Scale {
                        x: dy,
                        factor_bits: (-1.0f32).to_bits(),
                    },
                    &[(mb.dims, mb.dtype)],
                    None,
                    0,
                )?[0];
                accum_grad(&mut joint, &mut grad_map, b, neg_dy)?;
            }

            IrOp::Mul { a, b } => {
                let dy = grad_map[&node.outputs[0]];
                let af = resolve_fwd(a, &val_remat_map);
                let bf = resolve_fwd(b, &val_remat_map);
                let ma = joint.values[a.0 as usize].clone();
                let mb = joint.values[b.0 as usize].clone();
                let da = joint.push_node(IrOp::Mul { a: dy, b: bf }, &[(ma.dims, ma.dtype)], None, 0)?[0];
                let db = joint.push_node(IrOp::Mul { a: dy, b: af }, &[(mb.dims, mb.dtype)], None, 0)?[0];
                accum_grad(&mut joint, &mut grad_map, a, da)?;
                accum_grad(&mut joint, &mut grad_map, b, db)?;
            }

            IrOp::Scale { x, factor_bits } => {
                let dy = grad_map[&node.outputs[0]];
                let mx = joint.values[x.0 as usize].clone();
                let dx = joint.push_node(
                    IrOp::Scale { x: dy, factor_bits },
                    &[(mx.dims, mx.dtype)],
                    None,
                    0,
                )?[0];
                accum_grad(&mut joint, &mut grad_map, x, dx)?;
            }

            IrOp::Activation { x, op } => {
                let dy = grad_map[&node.outputs[0]];
                let xf = resolve_fwd(x, &val_remat_map);
                let mx = joint.values[x.0 as usize].clone();
                let dx = joint.push_node(
                    IrOp::ActivationBwd { dy, x: xf, op },
                    &[(mx.dims, mx.dtype)],
                    None,
                    0,
                )?[0];
                accum_grad(&mut joint, &mut grad_map, x, dx)?;
            }

            IrOp::AddBias { x, bias, axis } => {
                let dy = grad_map[&node.outputs[0]];
                let mb = joint.values[bias.0 as usize].clone();
                accum_grad(&mut joint, &mut grad_map, x, dy)?;
                let db = joint.push_node(
                    IrOp::BiasBwd {
                        dy,
                        axis,
                        dim: mb.dims[0] as usize,
                    },
                    &[(mb.dims, mb.dtype)],
                    None,
                    0,
                )?[0];
                accum_grad(&mut joint, &mut grad_map, bias, db)?;
            }

            IrOp::RmsNorm { x, w, eps_bits } => {
                let dy = grad_map[&node.outputs[0]];
                let xf = resolve_fwd(x, &val_remat_map);
                let wf = resolve_fwd(w, &val_remat_map);
                let mx = joint.values[x.0 as usize].clone();
                let mw = joint.values[w.0 as usize].clone();
                let outs = joint.push_node(
                    IrOp::RmsNormBwd {
                        dy,
                        x: xf,
                        w: wf,
                        eps_bits,
                    },
                    &[(mx.dims, mx.dtype), (mw.dims, mw.dtype)],
                    None,
                    0,
                )?;
                accum_grad(&mut joint, &mut grad_map, x, outs[0])?;
                accum_grad(&mut joint, &mut grad_map, w, outs[1])?;
            }

            IrOp::MatMul {
                a,
                b,
                transpose_a,
                transpose_b,
            } => {
                let dy = grad_map[&node.outputs[0]];
                let af = resolve_fwd(a, &val_remat_map);
                let bf = resolve_fwd(b, &val_remat_map);
                let ma = joint.values[a.0 as usize].clone();
                let mb = joint.values[b.0 as usize].clone();
                if transpose_a {
                    return Err(ComputeError::InvalidArgument(
                        "forward MatMul with transpose_a=true not supported in autodiff",
                    ));
                }
                let (da_op, db_op) = if transpose_b {
                    // Forward: Y = A @ B^T => dA = dY @ B, dB = dY^T @ A
                    (
                        IrOp::MatMul {
                            a: dy,
                            b: bf,
                            transpose_a: false,
                            transpose_b: false,
                        },
                        IrOp::MatMul {
                            a: dy,
                            b: af,
                            transpose_a: true,
                            transpose_b: false,
                        },
                    )
                } else {
                    // Forward: Y = A @ B => dA = dY @ B^T, dB = A^T @ dY
                    (
                        IrOp::MatMul {
                            a: dy,
                            b: bf,
                            transpose_a: false,
                            transpose_b: true,
                        },
                        IrOp::MatMul {
                            a: af,
                            b: dy,
                            transpose_a: true,
                            transpose_b: false,
                        },
                    )
                };
                let da = joint.push_node(da_op, &[(ma.dims, ma.dtype)], None, 0)?[0];
                let db = joint.push_node(db_op, &[(mb.dims, mb.dtype)], None, 0)?[0];
                accum_grad(&mut joint, &mut grad_map, a, da)?;
                accum_grad(&mut joint, &mut grad_map, b, db)?;
            }

            IrOp::SwiGlu { gate, up } => {
                let dy = grad_map[&node.outputs[0]];
                let gf = resolve_fwd(gate, &val_remat_map);
                let uf = resolve_fwd(up, &val_remat_map);
                let mg = joint.values[gate.0 as usize].clone();
                let mu = joint.values[up.0 as usize].clone();
                let outs = joint.push_node(
                    IrOp::SwiGluBwd {
                        dy,
                        gate: gf,
                        up: uf,
                    },
                    &[(mg.dims, mg.dtype), (mu.dims, mu.dtype)],
                    None,
                    0,
                )?;
                accum_grad(&mut joint, &mut grad_map, gate, outs[0])?;
                accum_grad(&mut joint, &mut grad_map, up, outs[1])?;
            }

            IrOp::FusedAddRmsNorm { a, b, w, eps_bits } => {
                let res_v = node.outputs[0];
                let norm_v = node.outputs[1];
                let mut d_res_total = grad_map.get(&res_v).copied();
                if let Some(&d_norm) = grad_map.get(&norm_v) {
                    let res_f = resolve_fwd(res_v, &val_remat_map);
                    let wf = resolve_fwd(w, &val_remat_map);
                    let mres = joint.values[res_v.0 as usize].clone();
                    let mw = joint.values[w.0 as usize].clone();
                    let outs = joint.push_node(
                        IrOp::RmsNormBwd {
                            dy: d_norm,
                            x: res_f,
                            w: wf,
                            eps_bits,
                        },
                        &[(mres.dims.clone(), mres.dtype), (mw.dims, mw.dtype)],
                        None,
                        0,
                    )?;
                    accum_grad(&mut joint, &mut grad_map, w, outs[1])?;
                    d_res_total = match d_res_total {
                        Some(prev) => Some(
                            joint.push_node(
                                IrOp::Add { a: prev, b: outs[0] },
                                &[(mres.dims, mres.dtype)],
                                None,
                                0,
                            )?[0],
                        ),
                        None => Some(outs[0]),
                    };
                }
                if let Some(dr) = d_res_total {
                    accum_grad(&mut joint, &mut grad_map, a, dr)?;
                    accum_grad(&mut joint, &mut grad_map, b, dr)?;
                }
            }

            IrOp::FusedBiasAct { x, bias, axis, op } => {
                let dy = grad_map[&node.outputs[0]];
                let xf = resolve_fwd(x, &val_remat_map);
                let bf = resolve_fwd(bias, &val_remat_map);
                let mx = joint.values[x.0 as usize].clone();
                let mb = joint.values[bias.0 as usize].clone();
                let pre = joint.push_node(
                    IrOp::AddBias {
                        x: xf,
                        bias: bf,
                        axis,
                    },
                    &[(mx.dims.clone(), mx.dtype)],
                    None,
                    0,
                )?[0];
                let dpre = joint.push_node(
                    IrOp::ActivationBwd { dy, x: pre, op },
                    &[(mx.dims, mx.dtype)],
                    None,
                    0,
                )?[0];
                accum_grad(&mut joint, &mut grad_map, x, dpre)?;
                let db = joint.push_node(
                    IrOp::BiasBwd {
                        dy: dpre,
                        axis,
                        dim: mb.dims[0] as usize,
                    },
                    &[(mb.dims, mb.dtype)],
                    None,
                    0,
                )?[0];
                accum_grad(&mut joint, &mut grad_map, bias, db)?;
            }

            IrOp::AddConst { x, .. } => {
                let dy = grad_map[&node.outputs[0]];
                accum_grad(&mut joint, &mut grad_map, x, dy)?;
            }

            IrOp::Neg { x } => {
                let dy = grad_map[&node.outputs[0]];
                let mx = joint.values[x.0 as usize].clone();
                let dx = joint.push_node(IrOp::Neg { x: dy }, &[(mx.dims, mx.dtype)], None, 0)?[0];
                accum_grad(&mut joint, &mut grad_map, x, dx)?;
            }

            IrOp::MulAdd { a, b, c } => {
                let dy = grad_map[&node.outputs[0]];
                let af = resolve_fwd(a, &val_remat_map);
                let bf = resolve_fwd(b, &val_remat_map);
                let ma = joint.values[a.0 as usize].clone();
                let da = joint.push_node(IrOp::Mul { a: dy, b: bf }, &[(ma.dims.clone(), ma.dtype)], None, 0)?[0];
                let db = joint.push_node(IrOp::Mul { a: dy, b: af }, &[(ma.dims, ma.dtype)], None, 0)?[0];
                accum_grad(&mut joint, &mut grad_map, a, da)?;
                accum_grad(&mut joint, &mut grad_map, b, db)?;
                accum_grad(&mut joint, &mut grad_map, c, dy)?;
            }

            IrOp::Div { .. }
            | IrOp::Abs { .. }
            | IrOp::Sqrt { .. }
            | IrOp::Rsqrt { .. }
            | IrOp::Exp { .. }
            | IrOp::Softcap { .. }
            | IrOp::Clamp { .. }
            | IrOp::GatedResidualMix { .. }
            | IrOp::FusedRegion { .. } => {
                return Err(ComputeError::InvalidArgument(
                    "autodiff must run before general FusedRegion lowering (or op lacks VJP)",
                ));
            }
        }
    }

    // 3. Assemble joint graph outputs: `[loss_val, param_grads..., input_grads...]`.
    let mut final_outputs = vec![loss_val];
    let mut param_grad_outputs = Vec::new();
    let mut input_grad_outputs = Vec::new();

    for node in joint.nodes.iter().take(fwd_node_count) {
        if !node.alive {
            continue;
        }
        match &node.op {
            IrOp::Param { param_idx, name } => {
                let pv = node.outputs[0];
                if let Some(&gv) = grad_map.get(&pv) {
                    let out_idx = final_outputs.len();
                    final_outputs.push(gv);
                    param_grad_outputs.push((*param_idx, name.clone(), out_idx));
                }
            }
            IrOp::Input { slot } => {
                let iv = node.outputs[0];
                if let Some(&gv) = grad_map.get(&iv) {
                    let out_idx = final_outputs.len();
                    final_outputs.push(gv);
                    input_grad_outputs.push((*slot, out_idx));
                }
            }
            _ => {}
        }
    }

    joint.outputs = final_outputs;
    Ok(GradGraphResult {
        graph: joint,
        loss_output_idx: 0,
        param_grad_outputs,
        input_grad_outputs,
        rematerialized_nodes,
    })
}
