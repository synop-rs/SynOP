use std::fmt::Write as _;

use synop_compute::{ComputeError, ComputeResult};

use crate::fusion::{FusedMicroOp, FusedRegionIr, FusedRegionKind};

use super::c_family::f32_lit;
use super::{CodegenTarget, EmittedKernelArtifact, TileScheduleSpec};

fn emit_wgsl_micro_ops(
    out: &mut String,
    ops: &[FusedMicroOp],
    indent: &str,
    flat_idx: &str,
    col_idx: &str,
    store_enabled: bool,
) {
    for &op in ops {
        match op {
            FusedMicroOp::LoadInput {
                dst,
                in_idx,
                broadcast_last_dim,
            } => {
                let idx = if broadcast_last_dim { col_idx } else { flat_idx };
                let _ = writeln!(out, "{indent}v[{dst}] = in{in_idx}[{idx}];");
            }
            FusedMicroOp::ConstF32 { dst, bits } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {};", f32_lit(bits));
            }
            FusedMicroOp::Add { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] + v[{b}];");
            }
            FusedMicroOp::Sub { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] - v[{b}];");
            }
            FusedMicroOp::Mul { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] * v[{b}];");
            }
            FusedMicroOp::Div { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] / v[{b}];");
            }
            FusedMicroOp::Fma { dst, a, b, c } => {
                let _ = writeln!(out, "{indent}v[{dst}] = fma(v[{a}], v[{b}], v[{c}]);");
            }
            FusedMicroOp::Neg { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = -v[{x}];");
            }
            FusedMicroOp::Abs { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = abs(v[{x}]);");
            }
            FusedMicroOp::Sqrt { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = sqrt(v[{x}]);");
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                let _ = writeln!(out, "{indent}v[{dst}] = inverseSqrt(v[{x}] + {});", f32_lit(eps_bits));
            }
            FusedMicroOp::Exp { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = exp(v[{x}]);");
            }
            FusedMicroOp::Tanh { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = tanh(v[{x}]);");
            }
            FusedMicroOp::Sigmoid { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = 1.0f / (1.0f + exp(-v[{x}]));");
            }
            FusedMicroOp::Relu { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = max(v[{x}], 0.0f);");
            }
            FusedMicroOp::Silu { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{x}] / (1.0f + exp(-v[{x}]));");
            }
            FusedMicroOp::Gelu { dst, x } => {
                let _ = writeln!(
                    out,
                    "{indent}let _gx_{dst} = v[{x}]; v[{dst}] = 0.5f * _gx_{dst} * (1.0f + tanh(0.79788456f * (_gx_{dst} + 0.044715f * _gx_{dst} * _gx_{dst} * _gx_{dst})));"
                );
            }
            FusedMicroOp::Softcap { dst, x, cap_bits } => {
                let cap = f32_lit(cap_bits);
                let _ = writeln!(out, "{indent}v[{dst}] = ({cap}) * tanh(v[{x}] / ({cap}));");
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                let _ = writeln!(
                    out,
                    "{indent}v[{dst}] = clamp(v[{x}], {}, {});",
                    f32_lit(min_bits),
                    f32_lit(max_bits)
                );
            }
            FusedMicroOp::ActBwd { dst, dy, x, op_tag } => match op_tag {
                0 => {
                    let _ = writeln!(out, "{indent}v[{dst}] = select(0.0f, v[{dy}], v[{x}] > 0.0f);");
                }
                _ => {
                    let _ = writeln!(
                        out,
                        "{indent}let _as_{dst} = 1.0f / (1.0f + exp(-v[{x}])); v[{dst}] = v[{dy}] * _as_{dst} * (1.0f - _as_{dst});"
                    );
                }
            },
            FusedMicroOp::StoreOutput { out_idx, src } => {
                if store_enabled {
                    let _ = writeln!(out, "{indent}out{out_idx}[{flat_idx}] = v[{src}];");
                }
            }
            FusedMicroOp::RowRmsRstd { .. } => {}
        }
    }
}

pub(super) fn emit_wgsl_source(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_wgsl_{fp:016x}");
    let mut s = String::with_capacity(2048);
    let mut b = 0usize;
    for i in 0..region.external_inputs.len() {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read> in{i}: array<f32>;");
        b += 1;
    }
    for o in 0..region.num_outputs {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read_write> out{o}: array<f32>;");
        b += 1;
    }
    let _ = writeln!(s, "struct Dims {{ d0: u32, d1: u32 }}\n@group(0) @binding({b}) var<uniform> dims: Dims;");
    let wg = schedule.block_threads.max(1);
    if matches!(region.kind, FusedRegionKind::RowRmsNormFused { .. }) {
        let _ = writeln!(s, "var<workgroup> smem: array<f32, {wg}>;");
    }
    let _ = writeln!(
        s,
        "@compute @workgroup_size({wg})\nfn {entry}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{"
    );
    let n_v = region.num_vregs.max(1);
    let _ = writeln!(s, "\tvar v: array<f32, {n_v}>;");
    match region.kind {
        FusedRegionKind::Elementwise1D { .. } => {
            s.push_str("\tlet idx = gid.x;\n\tif (idx >= dims.d0) { return; }\n");
            emit_wgsl_micro_ops(&mut s, &region.ops, "\t", "idx", "idx", true);
        }
        FusedRegionKind::Elementwise2D { .. } => {
            s.push_str("\tlet r = wid.x;\n\tif (r >= dims.d0) { return; }\n\tlet base = r * dims.d1;\n");
            let _ = writeln!(s, "\tfor (var c: u32 = lid.x; c < dims.d1; c = c + {wg}u) {{");
            s.push_str("\t\tlet idx = base + c;\n");
            emit_wgsl_micro_ops(&mut s, &region.ops, "\t\t", "idx", "c", true);
            s.push_str("\t}\n");
        }
        FusedRegionKind::RowRmsNormFused { .. } => {
            let (pre, barrier, post) = region.split_rms_barrier().ok_or(
                ComputeError::InvalidArgument("RowRmsNormFused missing barrier"),
            )?;
            let FusedMicroOp::RowRmsRstd {
                dst: rstd_reg,
                x: rms_in,
                eps_bits,
            } = barrier
            else {
                unreachable!()
            };
            s.push_str("\tlet r = wid.x;\n\tif (r >= dims.d0) { return; }\n\tlet base = r * dims.d1;\n\tvar ss: f32 = 0.0f;\n");
            let _ = writeln!(s, "\tfor (var c: u32 = lid.x; c < dims.d1; c = c + {wg}u) {{");
            s.push_str("\t\tlet idx = base + c;\n");
            emit_wgsl_micro_ops(&mut s, pre, "\t\t", "idx", "c", true);
            let _ = writeln!(s, "\t\tss = fma(v[{rms_in}], v[{rms_in}], ss);");
            s.push_str("\t}\n\tsmem[lid.x] = ss;\n\tworkgroupBarrier();\n");
            let _ = writeln!(
                s,
                "\tvar stride: u32 = {wg}u >> 1u;\n\twhile (stride > 0u) {{\n\t\tif (lid.x < stride) {{ smem[lid.x] = smem[lid.x] + smem[lid.x + stride]; }}\n\t\tworkgroupBarrier();\n\t\tstride = stride >> 1u;\n\t}}"
            );
            let _ = writeln!(
                s,
                "\tlet _rstd = inverseSqrt(smem[0] / f32(dims.d1) + {});",
                f32_lit(eps_bits)
            );
            let _ = writeln!(s, "\tfor (var c: u32 = lid.x; c < dims.d1; c = c + {wg}u) {{");
            s.push_str("\t\tlet idx = base + c;\n");
            emit_wgsl_micro_ops(&mut s, pre, "\t\t", "idx", "c", false);
            let _ = writeln!(s, "\t\tv[{rstd_reg}] = _rstd;");
            emit_wgsl_micro_ops(&mut s, post, "\t\t", "idx", "c", true);
            s.push_str("\t}\n");
        }
    }
    s.push_str("}\n");
    Ok(EmittedKernelArtifact {
        target: CodegenTarget::WebGpuWgsl,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: CodegenTarget::WebGpuWgsl.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}
