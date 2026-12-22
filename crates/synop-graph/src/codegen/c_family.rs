use std::fmt::Write as _;

use synop_compute::{ComputeError, ComputeResult};

use crate::fusion::{FusedMicroOp, FusedRegionIr, FusedRegionKind};

use super::{CodegenTarget, EmittedKernelArtifact, TileScheduleSpec};

// ============================================================================
// Built-in Target Emitters (CUDA C, PTX, HIP, MSL, WGSL, SPIR-V Binary, C99)
// ============================================================================

#[inline]
pub(super) fn f32_lit(bits: u32) -> String {
    let v = f32::from_bits(bits);
    if v.fract() == 0.0 && v.abs() < 1e7 {
        format!("{v:.1}f")
    } else {
        format!("{v:.8e}f")
    }
}

/// Emits C-family micro-op body (shared cleanly across CUDA C, ROCm HIP, Metal MSL, Portable C99).
fn emit_c_family_micro_ops(
    out: &mut String,
    ops: &[FusedMicroOp],
    indent: &str,
    flat_idx: &str,
    col_idx: &str,
    store_enabled: bool,
    is_msl: bool,
    is_c99: bool,
) {
    let f_exp = if is_msl { "exp" } else { "expf" };
    let f_tanh = if is_msl { "tanh" } else { "tanhf" };
    let f_sqrt = if is_msl { "sqrt" } else { "sqrtf" };
    let f_fabs = if is_msl { "fabs" } else { "fabsf" };
    let f_fma = if is_msl { "fma" } else { "fmaf" };
    let f_fmax = if is_msl { "max" } else { "fmaxf" };
    let f_fmin = if is_msl { "min" } else { "fminf" };
    let _ = is_c99;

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
                let _ = writeln!(out, "{indent}v[{dst}] = {f_fma}(v[{a}], v[{b}], v[{c}]);");
            }
            FusedMicroOp::Neg { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = -v[{x}];");
            }
            FusedMicroOp::Abs { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_fabs}(v[{x}]);");
            }
            FusedMicroOp::Sqrt { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_sqrt}(v[{x}]);");
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                let eps = f32_lit(eps_bits);
                let _ = writeln!(out, "{indent}v[{dst}] = 1.0f / {f_sqrt}(v[{x}] + {eps});");
            }
            FusedMicroOp::Exp { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_exp}(v[{x}]);");
            }
            FusedMicroOp::Tanh { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_tanh}(v[{x}]);");
            }
            FusedMicroOp::Sigmoid { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = 1.0f / (1.0f + {f_exp}(-v[{x}]));");
            }
            FusedMicroOp::Relu { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_fmax}(v[{x}], 0.0f);");
            }
            FusedMicroOp::Silu { dst, x } => {
                let _ = writeln!(
                    out,
                    "{indent}v[{dst}] = v[{x}] / (1.0f + {f_exp}(-v[{x}]));"
                );
            }
            FusedMicroOp::Gelu { dst, x } => {
                let _ = writeln!(
                    out,
                    "{indent}{{ float _x = v[{x}]; float _t = {f_tanh}(0.79788456f * (_x + 0.044715f * _x * _x * _x)); v[{dst}] = 0.5f * _x * (1.0f + _t); }}"
                );
            }
            FusedMicroOp::Softcap { dst, x, cap_bits } => {
                let cap = f32_lit(cap_bits);
                let _ = writeln!(
                    out,
                    "{indent}v[{dst}] = ({cap}) * {f_tanh}(v[{x}] / ({cap}));"
                );
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                let lo = f32_lit(min_bits);
                let hi = f32_lit(max_bits);
                let _ = writeln!(
                    out,
                    "{indent}v[{dst}] = {f_fmin}({f_fmax}(v[{x}], {lo}), {hi});"
                );
            }
            FusedMicroOp::ActBwd { dst, dy, x, op_tag } => match op_tag {
                0 => {
                    let _ = writeln!(out, "{indent}v[{dst}] = (v[{x}] > 0.0f) ? v[{dy}] : 0.0f;");
                }
                2 => {
                    let _ = writeln!(
                        out,
                        "{indent}{{ float _x = v[{x}]; float _s = 1.0f / (1.0f + {f_exp}(-_x)); v[{dst}] = v[{dy}] * (_s + _x * _s * (1.0f - _s)); }}"
                    );
                }
                3 => {
                    let _ = writeln!(
                        out,
                        "{indent}{{ float _s = 1.0f / (1.0f + {f_exp}(-v[{x}])); v[{dst}] = v[{dy}] * _s * (1.0f - _s); }}"
                    );
                }
                4 => {
                    let _ = writeln!(
                        out,
                        "{indent}{{ float _t = {f_tanh}(v[{x}]); v[{dst}] = v[{dy}] * (1.0f - _t * _t); }}"
                    );
                }
                _ => {
                    let _ = writeln!(
                        out,
                        "{indent}{{ float _x = v[{x}]; float _x2 = _x * _x; float _t = {f_tanh}(0.79788456f * (_x + 0.044715f * _x * _x2)); v[{dst}] = v[{dy}] * (0.5f * (1.0f + _t) + 0.5f * _x * (1.0f - _t * _t) * 0.79788456f * (1.0f + 0.134145f * _x2)); }}"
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

pub(super) fn emit_cuda_or_hip_source(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
    sm_arch: u32,
    is_hip: bool,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_fused_{fp:016x}");
    let mut s = String::with_capacity(2048);
    if is_hip {
        s.push_str("#include <hip/hip_runtime.h>\n");
    }
    s.push_str("extern \"C\" {\n");
    if matches!(region.kind, FusedRegionKind::RowRmsNormFused { .. }) {
        if is_hip {
            s.push_str(
                "__device__ __forceinline__ float _synop_block_sum(float v) {\n\
                 \t__shared__ float smem[64];\n\
                 \tfor (int o = warpSize >> 1; o > 0; o >>= 1) v += __shfl_down(v, o);\n\
                 \tint lane = threadIdx.x % warpSize; int wid = threadIdx.x / warpSize;\n\
                 \tif (lane == 0) smem[wid] = v;\n\
                 \t__syncthreads();\n\
                 \tint nw = (blockDim.x + warpSize - 1) / warpSize;\n\
                 \tv = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;\n\
                 \tif (wid == 0) { for (int o = warpSize >> 1; o > 0; o >>= 1) v += __shfl_down(v, o); }\n\
                 \t__shared__ float tot; if (threadIdx.x == 0) tot = v; __syncthreads(); return tot;\n\
                 }\n",
            );
        } else {
            s.push_str(
                "__device__ __forceinline__ float _synop_block_sum(float v) {\n\
                 \t__shared__ float smem[32];\n\
                 \tfor (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);\n\
                 \tint lane = threadIdx.x & 31; int wid = threadIdx.x >> 5;\n\
                 \tif (lane == 0) smem[wid] = v;\n\
                 \t__syncthreads();\n\
                 \tint nw = (blockDim.x + 31) >> 5;\n\
                 \tv = (threadIdx.x < nw) ? smem[lane] : 0.0f;\n\
                 \tif (wid == 0) { for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o); }\n\
                 \t__shared__ float tot; if (threadIdx.x == 0) tot = v; __syncthreads(); return tot;\n\
                 }\n",
            );
        }
    }

    let _ = write!(s, "__global__ void {entry}(");
    for i in 0..region.external_inputs.len() {
        let _ = write!(s, "const float* __restrict__ in{i}, ");
    }
    for o in 0..region.num_outputs {
        let _ = write!(s, "float* __restrict__ out{o}, ");
    }
    s.push_str("unsigned long long dim0, unsigned long long dim1) {\n");
    let n_vregs = region.num_vregs.max(1);
    let _ = writeln!(s, "\tfloat v[{n_vregs}];");

    match region.kind {
        FusedRegionKind::Elementwise1D { .. } => {
            s.push_str("\tunsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n");
            s.push_str("\tif (idx >= dim0) return;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t", "idx", "idx", true, false, false);
        }
        FusedRegionKind::Elementwise2D { .. } => {
            s.push_str("\tunsigned long long r = blockIdx.x;\n\tif (r >= dim0) return;\n");
            s.push_str("\tunsigned long long base = r * dim1;\n");
            s.push_str("\tfor (unsigned long long c = threadIdx.x; c < dim1; c += blockDim.x) {\n");
            s.push_str("\t\tunsigned long long idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t\t", "idx", "c", true, false, false);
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
            s.push_str("\tunsigned long long r = blockIdx.x;\n\tif (r >= dim0) return;\n");
            s.push_str("\tunsigned long long base = r * dim1;\n");
            s.push_str("\tfloat ss = 0.0f;\n");
            s.push_str("\tfor (unsigned long long c = threadIdx.x; c < dim1; c += blockDim.x) {\n");
            s.push_str("\t\tunsigned long long idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t", "idx", "c", true, false, false);
            let _ = writeln!(s, "\t\tss = fmaf(v[{rms_in}], v[{rms_in}], ss);");
            s.push_str("\t}\n");
            let eps = f32_lit(eps_bits);
            let _ = writeln!(
                s,
                "\tfloat _rstd = rsqrtf(_synop_block_sum(ss) / (float)dim1 + {eps});"
            );
            s.push_str("\tfor (unsigned long long c = threadIdx.x; c < dim1; c += blockDim.x) {\n");
            s.push_str("\t\tunsigned long long idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t", "idx", "c", false, false, false);
            let _ = writeln!(s, "\t\tv[{rstd_reg}] = _rstd;");
            emit_c_family_micro_ops(&mut s, post, "\t\t", "idx", "c", true, false, false);
            s.push_str("\t}\n");
        }
    }
    s.push_str("}\n}\n");

    let target = if is_hip {
        CodegenTarget::RocmHip
    } else {
        CodegenTarget::CudaC { sm_arch }
    };
    Ok(EmittedKernelArtifact {
        target,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: target.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}

pub(super) fn emit_cuda_ptx_source(
    region: &FusedRegionIr,
    sm_arch: u32,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_ptx_{fp:016x}");
    let mut s = String::with_capacity(1024);
    let ptx_ver = if sm_arch >= 100 { "8.7" } else { "8.0" };
    let _ = writeln!(s, ".version {ptx_ver}\n.target sm_{sm_arch}\n.address_size 64\n");
    let _ = write!(s, ".visible .entry {entry}(\n");
    for i in 0..region.external_inputs.len() {
        let _ = writeln!(s, "\t.param .u64 p_in{i},");
    }
    for o in 0..region.num_outputs {
        let _ = writeln!(s, "\t.param .u64 p_out{o},");
    }
    s.push_str("\t.param .u64 p_n\n)\n{\n");
    let n_v = region.num_vregs.max(1);
    let _ = writeln!(s, "\t.reg .pred %p<2>;");
    let _ = writeln!(s, "\t.reg .b32 %r<4>;");
    let _ = writeln!(s, "\t.reg .b64 %rd<8>;");
    let _ = writeln!(s, "\t.reg .f32 %f<{}>;\n", n_v + 4);
    s.push_str(
        "\tmov.u32 %r0, %ctaid.x;\n\
         \tmov.u32 %r1, %ntid.x;\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tmad.lo.s32 %r0, %r0, %r1, %r2;\n\
         \tcvt.u64.u32 %rd0, %r0;\n\
         \tld.param.u64 %rd1, [p_n];\n\
         \tsetp.ge.u64 %p0, %rd0, %rd1;\n\
         \t@%p0 bra L_DONE;\n\
         \tshl.b64 %rd2, %rd0, 2;\n",
    );
    let t0 = n_v;
    let t1 = n_v + 1;
    for &op in &region.ops {
        match op {
            FusedMicroOp::LoadInput { dst, in_idx, .. } => {
                let _ = writeln!(
                    s,
                    "\tld.param.u64 %rd3, [p_in{in_idx}];\n\tadd.u64 %rd3, %rd3, %rd2;\n\tld.global.f32 %f{dst}, [%rd3];"
                );
            }
            FusedMicroOp::ConstF32 { dst, bits } => {
                let _ = writeln!(s, "\tmov.b32 %f{dst}, 0x{bits:08X};");
            }
            FusedMicroOp::Add { dst, a, b } => {
                let _ = writeln!(s, "\tadd.f32 %f{dst}, %f{a}, %f{b};");
            }
            FusedMicroOp::Sub { dst, a, b } => {
                let _ = writeln!(s, "\tsub.f32 %f{dst}, %f{a}, %f{b};");
            }
            FusedMicroOp::Mul { dst, a, b } => {
                let _ = writeln!(s, "\tmul.f32 %f{dst}, %f{a}, %f{b};");
            }
            FusedMicroOp::Div { dst, a, b } => {
                let _ = writeln!(s, "\tdiv.rn.f32 %f{dst}, %f{a}, %f{b};");
            }
            FusedMicroOp::Fma { dst, a, b, c } => {
                let _ = writeln!(s, "\tfma.rn.f32 %f{dst}, %f{a}, %f{b}, %f{c};");
            }
            FusedMicroOp::Neg { dst, x } => {
                let _ = writeln!(s, "\tneg.f32 %f{dst}, %f{x};");
            }
            FusedMicroOp::Abs { dst, x } => {
                let _ = writeln!(s, "\tabs.f32 %f{dst}, %f{x};");
            }
            FusedMicroOp::Sqrt { dst, x } => {
                let _ = writeln!(s, "\tsqrt.rn.f32 %f{dst}, %f{x};");
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{eps_bits:08X};\n\tadd.f32 %f{t0}, %f{x}, %f{t0};\n\tsqrt.rn.f32 %f{t0}, %f{t0};\n\trcp.rn.f32 %f{dst}, %f{t0};"
                );
            }
            FusedMicroOp::Relu { dst, x } => {
                let _ = writeln!(s, "\tmov.b32 %f{t0}, 0x00000000;\n\tmax.f32 %f{dst}, %f{x}, %f{t0};");
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{min_bits:08X};\n\tmax.f32 %f{t1}, %f{x}, %f{t0};\n\tmov.b32 %f{t0}, 0x{max_bits:08X};\n\tmin.f32 %f{dst}, %f{t1}, %f{t0};"
                );
            }
            FusedMicroOp::Exp { dst, x } => {
                // exp(x) = ex2(x * log2(e))
                let log2e = core::f32::consts::LOG2_E.to_bits();
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{log2e:08X};\n\tmul.f32 %f{t0}, %f{x}, %f{t0};\n\tex2.approx.f32 %f{dst}, %f{t0};"
                );
            }
            FusedMicroOp::Sigmoid { dst, x } => {
                let nlog2e = (-core::f32::consts::LOG2_E).to_bits();
                let one = 1.0f32.to_bits();
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{nlog2e:08X};\n\tmul.f32 %f{t0}, %f{x}, %f{t0};\n\tex2.approx.f32 %f{t0}, %f{t0};\n\tmov.b32 %f{t1}, 0x{one:08X};\n\tadd.f32 %f{t0}, %f{t0}, %f{t1};\n\trcp.rn.f32 %f{dst}, %f{t0};"
                );
            }
            FusedMicroOp::Silu { dst, x } => {
                let nlog2e = (-core::f32::consts::LOG2_E).to_bits();
                let one = 1.0f32.to_bits();
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{nlog2e:08X};\n\tmul.f32 %f{t0}, %f{x}, %f{t0};\n\tex2.approx.f32 %f{t0}, %f{t0};\n\tmov.b32 %f{t1}, 0x{one:08X};\n\tadd.f32 %f{t0}, %f{t0}, %f{t1};\n\tdiv.rn.f32 %f{dst}, %f{x}, %f{t0};"
                );
            }
            FusedMicroOp::StoreOutput { out_idx, src } => {
                let _ = writeln!(
                    s,
                    "\tld.param.u64 %rd3, [p_out{out_idx}];\n\tadd.u64 %rd3, %rd3, %rd2;\n\tst.global.f32 [%rd3], %f{src};"
                );
            }
            _ => {
                // Complex transcendentals / row barriers lower cleanly through `CudaC` NVRTC target.
                return Err(ComputeError::InvalidArgument(
                    "CudaPtx direct emitter supports Elementwise1D core/exp/sigmoid/silu ops; use CodegenTarget::CudaC for RowRmsNorm/Gelu/Softcap",
                ));
            }
        }
    }
    s.push_str("L_DONE:\n\tret;\n}\n");
    let target = CodegenTarget::CudaPtx { sm_arch };
    Ok(EmittedKernelArtifact {
        target,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: target.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}

pub(super) fn emit_metal_msl_source(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_msl_{fp:016x}");
    let mut s = String::with_capacity(2048);
    s.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
    let _ = write!(s, "kernel void {entry}(\n");
    let mut bind = 0usize;
    for i in 0..region.external_inputs.len() {
        let _ = writeln!(s, "\tdevice const float* in{i} [[buffer({bind})]],");
        bind += 1;
    }
    for o in 0..region.num_outputs {
        let _ = writeln!(s, "\tdevice float* out{o} [[buffer({bind})]],");
        bind += 1;
    }
    let _ = writeln!(s, "\tconstant uint2& dims [[buffer({bind})]],");
    s.push_str("\tuint gid [[thread_position_in_grid]],\n\tuint tid [[thread_index_in_threadgroup]],\n\tuint tgid [[threadgroup_position_in_grid]],\n\tuint tgsize [[threads_per_threadgroup]]) {\n");
    let n_vregs = region.num_vregs.max(1);
    let _ = writeln!(s, "\tfloat v[{n_vregs}];");
    match region.kind {
        FusedRegionKind::Elementwise1D { .. } => {
            s.push_str("\tif (gid >= dims.x) return;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t", "gid", "gid", true, true, false);
        }
        FusedRegionKind::Elementwise2D { .. } => {
            s.push_str("\tif (tgid >= dims.x) return;\n\tuint base = tgid * dims.y;\n");
            s.push_str("\tfor (uint c = tid; c < dims.y; c += tgsize) {\n\t\tuint idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t\t", "idx", "c", true, true, false);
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
            s.push_str("\tthreadgroup float smem[32];\n\tif (tgid >= dims.x) return;\n\tuint base = tgid * dims.y;\n\tfloat ss = 0.0f;\n");
            s.push_str("\tfor (uint c = tid; c < dims.y; c += tgsize) {\n\t\tuint idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t", "idx", "c", true, true, false);
            let _ = writeln!(s, "\t\tss = fma(v[{rms_in}], v[{rms_in}], ss);");
            s.push_str("\t}\n");
            s.push_str("\tfloat wsum = simd_sum(ss); if ((tid & 31u) == 0u) smem[tid >> 5] = wsum;\n\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n");
            s.push_str("\tfloat tot = (tid < ((tgsize + 31u) >> 5)) ? smem[tid] : 0.0f; tot = simd_sum(tot);\n");
            let eps = f32_lit(eps_bits);
            let _ = writeln!(s, "\tthreadgroup float g_rstd; if (tid == 0u) g_rstd = rsqrt(tot / float(dims.y) + {eps});\n\tthreadgroup_barrier(mem_flags::mem_threadgroup);");
            s.push_str("\tfor (uint c = tid; c < dims.y; c += tgsize) {\n\t\tuint idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t", "idx", "c", false, true, false);
            let _ = writeln!(s, "\t\tv[{rstd_reg}] = g_rstd;");
            emit_c_family_micro_ops(&mut s, post, "\t\t", "idx", "c", true, true, false);
            s.push_str("\t}\n");
        }
    }
    s.push_str("}\n");
    Ok(EmittedKernelArtifact {
        target: CodegenTarget::MetalMsl,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: CodegenTarget::MetalMsl.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}

pub(super) fn emit_portable_c99_source(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_c99_{fp:016x}");
    let mut s = String::with_capacity(2048);
    s.push_str("#include <math.h>\n#include <stddef.h>\n#include <stdint.h>\n\n");
    // Exact match to `synop_hal::CpuJitEntryFn` C-ABI!
    let _ = writeln!(
        s,
        "void {entry}(void* const* bufs, const uint64_t* scalars, size_t begin, size_t end) {{"
    );
    s.push_str("\t(void)scalars;\n");
    for i in 0..region.external_inputs.len() {
        let _ = writeln!(s, "\tconst float* in{i} = (const float*)bufs[{i}];");
    }
    let n_in = region.external_inputs.len();
    for o in 0..region.num_outputs {
        let _ = writeln!(s, "\tfloat* out{o} = (float*)bufs[{}];", n_in + o);
    }
    let n_v = region.num_vregs.max(1);
    let _ = writeln!(s, "\tfloat v[{n_v}];");
    match region.kind {
        FusedRegionKind::Elementwise1D { .. } => {
            s.push_str("\tfor (size_t i = begin; i < end; ++i) {\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t\t", "i", "i", true, false, true);
            s.push_str("\t}\n");
        }
        FusedRegionKind::Elementwise2D { cols, .. } => {
            let _ = writeln!(s, "\tconst size_t cols = {cols}ULL;");
            s.push_str("\tfor (size_t r = begin; r < end; ++r) {\n\t\tsize_t base = r * cols;\n");
            s.push_str("\t\tfor (size_t c = 0; c < cols; ++c) {\n\t\t\tsize_t idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t\t\t", "idx", "c", true, false, true);
            s.push_str("\t\t}\n\t}\n");
        }
        FusedRegionKind::RowRmsNormFused { cols, .. } => {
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
            let _ = writeln!(s, "\tconst size_t cols = {cols}ULL;");
            s.push_str("\tfor (size_t r = begin; r < end; ++r) {\n\t\tsize_t base = r * cols;\n\t\tfloat ss = 0.0f;\n");
            s.push_str("\t\tfor (size_t c = 0; c < cols; ++c) {\n\t\t\tsize_t idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t\t", "idx", "c", true, false, true);
            let _ = writeln!(s, "\t\t\tss = fmaf(v[{rms_in}], v[{rms_in}], ss);");
            s.push_str("\t\t}\n");
            let _ = writeln!(
                s,
                "\t\tfloat _rstd = 1.0f / sqrtf(ss / (float)cols + {});",
                f32_lit(eps_bits)
            );
            s.push_str("\t\tfor (size_t c = 0; c < cols; ++c) {\n\t\t\tsize_t idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t\t", "idx", "c", false, false, true);
            let _ = writeln!(s, "\t\t\tv[{rstd_reg}] = _rstd;");
            emit_c_family_micro_ops(&mut s, post, "\t\t\t", "idx", "c", true, false, true);
            s.push_str("\t\t}\n\t}\n");
        }
    }
    s.push_str("}\n");
    Ok(EmittedKernelArtifact {
        target: CodegenTarget::PortableC99,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: CodegenTarget::PortableC99.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}
