//! Phase J3 (Unified Multi-Target Codegen SPI + SPIR-V Binary + Real C99 Cross-Compile) &
//! Phase J4 (Symbolic Dynamic-Shape JIT + 4-Tier Tiered Compilation + SYNPAOT3 + LoopedGraphRunner)
//! Comprehensive CPU-Only Verification Suite (`CUDA_VISIBLE_DEVICES=`).

use std::process::Command;
use std::sync::Arc;

use synop_compute::{ActivationOp, ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_graph::{
    AttentionMaskPredicate, CodegenRegistry, CodegenTarget, FusionPolicy, GraphBuilder,
    GraphExecutor, IrOp, JitTier, LoopedGraphRunner, SymEngine, SymbolicJitExecutor,
    TieredJitEngine, optimize_graph_general, verify_spirv_binary,
};
use synop_hal::{
    DeviceKind, DynamicLib, ExecutionContext, KernelArgs, KernelSpec, LaunchGrid,
    LibrarySearchPolicy,
};

fn det_vec(len: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push(lo + u * (hi - lo));
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn j3_all_8_targets_codegen_spirv_verifier_and_real_c99_dlopen_cross_exec() {
    // 1. Elementwise1D fused region -> emit across ALL 8 targets (including PTX & SPIR-V binary!)
    let mut gb1 = GraphBuilder::new();
    let a = gb1.input(&[64], ScalarDType::F32).unwrap();
    let b = gb1.input(&[64], ScalarDType::F32).unwrap();
    let c = gb1.input(&[64], ScalarDType::F32).unwrap();
    let m = gb1.mul(a, b).unwrap();
    let fma = gb1.add(m, c).unwrap();
    let r = gb1.activation(fma, ActivationOp::Relu).unwrap();
    let cl = gb1.clamp(r, 0.0, 5.0).unwrap();
    gb1.set_outputs(&[cl]);
    let mut g1 = gb1.build().unwrap();
    optimize_graph_general(&mut g1, FusionPolicy::default());

    let region1 = g1
        .nodes
        .iter()
        .find_map(|n| match &n.op {
            IrOp::FusedRegion { region } if n.alive => Some(region.as_ref()),
            _ => None,
        })
        .expect("expected fused region");

    let reg = CodegenRegistry::global();
    for tgt in [
        CodegenTarget::X86_64Avx2Wx,
        CodegenTarget::CudaC { sm_arch: 90 },
        CodegenTarget::CudaPtx { sm_arch: 90 },
        CodegenTarget::RocmHip,
        CodegenTarget::MetalMsl,
        CodegenTarget::WebGpuWgsl,
        CodegenTarget::VulkanSpirv,
        CodegenTarget::PortableC99,
    ] {
        let art = reg.emit(region1, tgt, None).expect("codegen failed");
        assert!(!art.payload.is_empty());
        assert_eq!(art.hal_format_tag, tgt.hal_format_tag());
        match tgt {
            CodegenTarget::VulkanSpirv => {
                let insns = verify_spirv_binary(&art.payload).expect("valid SPIR-V 1.5 binary");
                assert!(insns >= 25, "expected real SPIR-V instructions, got {insns}");
            }
            CodegenTarget::CudaPtx { .. } => {
                let ptx = art.as_source_str().unwrap();
                assert!(ptx.contains(".version 8.0"));
                assert!(ptx.contains(".target sm_90"));
                assert!(ptx.contains("fma.rn.f32"));
            }
            CodegenTarget::CudaC { .. } => {
                let src = art.as_source_str().unwrap();
                assert!(src.contains("__global__ void") && src.contains("fmaf("));
            }
            CodegenTarget::RocmHip => {
                let src = art.as_source_str().unwrap();
                assert!(src.contains("#include <hip/hip_runtime.h>"));
            }
            CodegenTarget::MetalMsl => {
                let src = art.as_source_str().unwrap();
                assert!(src.contains("#include <metal_stdlib>") && src.contains("kernel void"));
            }
            CodegenTarget::WebGpuWgsl => {
                let src = art.as_source_str().unwrap();
                assert!(src.contains("@compute @workgroup_size") && src.contains("fma("));
            }
            CodegenTarget::PortableC99 => {
                let src = art.as_source_str().unwrap();
                assert!(src.contains("void synop_c99_") && src.contains("fmaf("));
            }
            CodegenTarget::X86_64Avx2Wx => {}
        }
    }

    // 2. Complex Multi-Output RowRmsNormFused -> emit across 6 full targets AND cross-compile
    //    PortableC99 via host `cc` + `DynamicLib` + `FMT_CPU_STATIC_FN` vs Native AVX2 JIT!
    let (rows, cols) = (13usize, 45usize);
    let mut gb2 = GraphBuilder::new();
    let x = gb2.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
    let y = gb2.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
    let w = gb2.input(&[cols as i64], ScalarDType::F32).unwrap();
    let res = gb2.add(x, y).unwrap();
    let norm = gb2.rmsnorm(res, w, 1e-5).unwrap();
    let cap = gb2.softcap(norm, 15.0).unwrap();
    let act = gb2.activation(cap, ActivationOp::Silu).unwrap();
    gb2.set_outputs(&[res, act]);
    let g2_raw = gb2.build().unwrap();
    let mut g2 = g2_raw.clone();
    optimize_graph_general(&mut g2, FusionPolicy::default());
    let region2 = g2
        .nodes
        .iter()
        .find_map(|n| match &n.op {
            IrOp::FusedRegion { region } if n.alive => Some(region.as_ref()),
            _ => None,
        })
        .unwrap();

    for tgt in [
        CodegenTarget::CudaC { sm_arch: 100 },
        CodegenTarget::RocmHip,
        CodegenTarget::MetalMsl,
        CodegenTarget::WebGpuWgsl,
    ] {
        let art = reg.emit(region2, tgt, None).unwrap();
        let src = art.as_source_str().unwrap();
        match tgt {
            CodegenTarget::CudaC { .. } => assert!(src.contains("__shfl_down_sync")),
            CodegenTarget::RocmHip => assert!(src.contains("warpSize")),
            CodegenTarget::MetalMsl => assert!(src.contains("simd_sum")),
            CodegenTarget::WebGpuWgsl => assert!(src.contains("workgroupBarrier()")),
            _ => {}
        }
    }

    // Real C99 compilation + dlopen + CpuDevice::launch cross-check!
    let c99_art = reg.emit(region2, CodegenTarget::PortableC99, None).unwrap();
    let c_path = std::env::temp_dir().join("synop_j3_test_kernel.c");
    let so_path = std::env::temp_dir().join("libsynop_j3_test_kernel.so");
    std::fs::write(&c_path, &c99_art.payload).unwrap();
    let cc_ok = Command::new("cc")
        .args(["-O2", "-shared", "-fPIC", "-std=c99"])
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .arg("-lm")
        .status()
        .map(|st| st.success())
        .unwrap_or(false);

    if cc_ok {
        let ctx = ComputeContext::cpu(2).unwrap();
        let vx = det_vec(rows * cols, 11, -2.0, 2.0);
        let vy = det_vec(rows * cols, 22, -2.0, 2.0);
        let vw = det_vec(cols, 33, 0.5, 1.5);

        // Run Native AVX2+FMA W^X JIT baseline
        let jit = GraphExecutor::compile_jit(Arc::clone(&ctx), g2_raw, FusionPolicy::default()).unwrap();
        jit.set_input_f32(0, &vx).unwrap();
        jit.set_input_f32(1, &vy).unwrap();
        jit.set_input_f32(2, &vw).unwrap();
        jit.execute().unwrap();
        let jit_res = jit.read_output_f32(0).unwrap();
        let jit_act = jit.read_output_f32(1).unwrap();

        // Load compiled C99 .so via L0 DynamicLib + FMT_CPU_STATIC_FN and launch on CpuDevice!
        let lib = DynamicLib::open(
            so_path.to_str().unwrap(),
            LibrarySearchPolicy::ExplicitAbsPathOnly,
        )
        .expect("dlopen compiled C99 kernel");
        let sym_cstr = std::ffi::CString::new(c99_art.entry_point.as_str()).unwrap();
        let sym_ptr = lib.get_symbol(&sym_cstr).expect("dlsym C99 entry");
        let ptr_bytes = (sym_ptr.as_ptr() as usize).to_ne_bytes();
        let spec = KernelSpec::new(
            &c99_art.entry_point,
            &c99_art.entry_point,
            DeviceKind::CPU,
            KernelSpec::FMT_CPU_STATIC_FN,
            &ptr_bytes,
        );
        let c99_kernel = ctx.device().compile_kernel(&spec).unwrap();

        let tx = DenseTensor::from_f32_slice(&ctx, &[rows as i64, cols as i64], &vx).unwrap();
        let ty = DenseTensor::from_f32_slice(&ctx, &[rows as i64, cols as i64], &vy).unwrap();
        let tw = DenseTensor::from_f32_slice(&ctx, &[cols as i64], &vw).unwrap();
        let t_out0 = DenseTensor::zeros_f32(&ctx, &[rows as i64, cols as i64]).unwrap();
        let t_out1 = DenseTensor::zeros_f32(&ctx, &[rows as i64, cols as i64]).unwrap();
        let bufs: [&dyn synop_hal::DeviceBuffer; 5] = [
            tx.buffer(),
            ty.buffer(),
            tw.buffer(),
            t_out0.buffer(),
            t_out1.buffer(),
        ];
        let args = KernelArgs::new(LaunchGrid::new_1d(1, rows as u32), &bufs, &[])
            .with_total_elems(rows);
        ctx.device()
            .launch(
                ctx.stream().as_ref(),
                c99_kernel.as_ref(),
                &args,
                &ExecutionContext::default(),
            )
            .unwrap();

        let c99_res = t_out0.to_f32_vec(&ctx).unwrap();
        let c99_act = t_out1.to_f32_vec(&ctx).unwrap();
        assert!(max_abs_diff(&jit_res, &c99_res) < 1e-6);
        assert!(max_abs_diff(&jit_act, &c99_act) < 1e-5);
        drop(lib);
    }
    let _ = std::fs::remove_file(&c_path);
    let _ = std::fs::remove_file(&so_path);
}

#[test]
fn j3_zero_branch_attention_mask_and_softcap_epilogue_specialization() {
    let modes = [
        AttentionMaskPredicate::Causal,
        AttentionMaskPredicate::Bidirectional,
        AttentionMaskPredicate::SlidingWindow { window_size: 4096 },
        AttentionMaskPredicate::BlockDiffusion { block_size: 32 },
        AttentionMaskPredicate::HybridPrefixBidirectional {
            prefix_len: 128,
            block_len: 16,
        },
    ];
    for m in modes {
        let cuda_ep = m.emit_score_epilogue("s", 0.125, Some(50.0), "q", "k", false);
        let wgsl_ep = m.emit_score_epilogue("s", 0.125, Some(50.0), "q", "k", true);
        assert!(cuda_ep.contains("tanhf(") && cuda_ep.contains("50.00000000f"));
        assert!(wgsl_ep.contains("select(-3.4028234e38f") && wgsl_ep.contains("tanh("));
    }
}

#[test]
fn j4_symbolic_dynamic_shape_zero_recompile_and_guard_invalidation() {
    let ctx = ComputeContext::cpu(4).unwrap();
    let cols = 64usize;

    // Build graph once with nominal shape `[16, 64]`, then execute dynamically across
    // `rows = [1, 7, 13, 64, 128, 259]` with ZERO recompilations!
    let build_graph = |r: usize| {
        let mut gb = GraphBuilder::new();
        let h = gb.input(&[r as i64, cols as i64], ScalarDType::F32).unwrap();
        let fx = gb.input(&[r as i64, cols as i64], ScalarDType::F32).unwrap();
        let g = gb.input(&[r as i64, cols as i64], ScalarDType::F32).unwrap();
        let w = gb.input(&[cols as i64], ScalarDType::F32).unwrap();
        let res = gb.gated_residual_mix(h, fx, g).unwrap();
        let norm = gb.rmsnorm(res, w, 1e-5).unwrap();
        let cap = gb.softcap(norm, 20.0).unwrap();
        let out = gb.activation(cap, ActivationOp::Silu).unwrap();
        gb.set_outputs(&[res, out]);
        gb.build().unwrap()
    };

    let mut sym_engine = SymEngine::new();
    let sym_rows = sym_engine.new_var("rows", 1, 4096);

    let mut sym_exec = SymbolicJitExecutor::compile(
        Arc::clone(&ctx),
        build_graph(16),
        FusionPolicy::default(),
        sym_engine,
        sym_rows,
        cols,
        1, // precision_epoch
        0, // adapter_tag
    )
    .unwrap();
    assert_eq!(sym_exec.recompile_count(), 1);

    let vw = det_vec(cols, 500, 0.7, 1.3);
    let tw = DenseTensor::from_f32_slice(&ctx, &[cols as i64], &vw).unwrap();

    for &dyn_rows in &[1usize, 7, 13, 64, 128, 259] {
        let vh = det_vec(dyn_rows * cols, 100 + dyn_rows as u64, -2.0, 2.0);
        let vfx = det_vec(dyn_rows * cols, 200 + dyn_rows as u64, -2.0, 2.0);
        let vg = det_vec(dyn_rows * cols, 300 + dyn_rows as u64, -2.0, 2.0);

        let th = DenseTensor::from_f32_slice(&ctx, &[dyn_rows as i64, cols as i64], &vh).unwrap();
        let tfx = DenseTensor::from_f32_slice(&ctx, &[dyn_rows as i64, cols as i64], &vfx).unwrap();
        let tg = DenseTensor::from_f32_slice(&ctx, &[dyn_rows as i64, cols as i64], &vg).unwrap();

        let sym_outs = sym_exec.execute_dynamic(&[th, tfx, tg, tw.clone()], 1, 0).unwrap();
        let sym_res = sym_outs[0].to_f32_vec(&ctx).unwrap();
        let sym_act = sym_outs[1].to_f32_vec(&ctx).unwrap();

        // Compare against concrete Unfused Eager baseline at exact `dyn_rows`!
        let eager = GraphExecutor::compile(Arc::clone(&ctx), build_graph(dyn_rows), false).unwrap();
        eager.set_input_f32(0, &vh).unwrap();
        eager.set_input_f32(1, &vfx).unwrap();
        eager.set_input_f32(2, &vg).unwrap();
        eager.set_input_f32(3, &vw).unwrap();
        eager.execute().unwrap();

        assert!(max_abs_diff(&sym_res, &eager.read_output_f32(0).unwrap()) < 1e-5);
        assert!(max_abs_diff(&sym_act, &eager.read_output_f32(1).unwrap()) < 2e-5);
    }

    // Zero recompilations across all 6 dynamic sequence lengths!
    assert_eq!(sym_exec.recompile_count(), 1);
    assert_eq!(sym_exec.cache_hits(), 6);

    // Guard bound violation (`rows = 5000 > 4096`) rejected cleanly by SymEngine!
    let big = DenseTensor::zeros_f32(&ctx, &[5000, cols as i64]).unwrap();
    assert!(sym_exec
        .execute_dynamic(&[big.clone(), big.clone(), big, tw.clone()], 1, 0)
        .is_err());

    // Precision epoch & adapter hot-swap trigger controlled guard bump!
    sym_exec.update_precision_epoch(2);
    sym_exec.update_adapter_tag(99);
    assert_eq!(sym_exec.recompile_count(), 3);
}

#[test]
fn j4_four_tier_promotion_and_synpaot3_frozen_bundle_roundtrip() {
    let ctx = ComputeContext::cpu(2).unwrap();
    let (rows, cols) = (12usize, 32usize);
    let mut gb = GraphBuilder::new();
    let x = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
    let w = gb
        .param(
            "rms_w",
            DenseTensor::from_f32_slice(&ctx, &[cols as i64], &det_vec(cols, 801, 0.8, 1.2)).unwrap(),
        )
        .unwrap();
    let s = gb.scale(x, 0.9).unwrap();
    let n = gb.rmsnorm(s, w, 1e-5).unwrap();
    let out = gb.activation(n, ActivationOp::Gelu).unwrap();
    gb.set_outputs(&[out]);
    let graph = gb.build().unwrap();

    let mut engine = TieredJitEngine::new(
        Arc::clone(&ctx),
        graph,
        FusionPolicy::default(),
        2, // promote to Tier 1 on call 2
        4, // promote to Tier 2 on call 4
    )
    .unwrap();
    let vx = det_vec(rows * cols, 802, -2.0, 2.0);

    // Call 1: Tier 0 (Eager)
    let out_t0 = engine.run_f32(&[&vx]).unwrap()[0].clone();
    assert_eq!(engine.current_tier(), JitTier::Tier0Eager);

    // Call 2 & 3: Tier 1 (Fused Native AVX2+FMA W^X JIT)
    let out_t1 = engine.run_f32(&[&vx]).unwrap()[0].clone();
    assert_eq!(engine.current_tier(), JitTier::Tier1FusedJit);
    let _ = engine.run_f32(&[&vx]).unwrap();

    // Call 4: Tier 2 (Multi-Target Specialized Artifacts Materialized)
    let out_t2 = engine.run_f32(&[&vx]).unwrap()[0].clone();
    assert_eq!(engine.current_tier(), JitTier::Tier2SpecializedCached);
    assert!(engine.artifacts().len() >= 5);

    // Freeze -> SYNPAOT3 binary bundle
    let mut frozen_bytes = engine.freeze_to_aot_v3_bytes().unwrap();
    assert_eq!(engine.current_tier(), JitTier::Tier3AotFrozen);

    // Reload from SYNPAOT3 directly into Tier 3 (pre-compiled W^X verified at load time!)
    let mut reloaded = TieredJitEngine::load_frozen_aot_v3(Arc::clone(&ctx), &frozen_bytes).unwrap();
    assert_eq!(reloaded.current_tier(), JitTier::Tier3AotFrozen);
    assert_eq!(reloaded.artifacts().len(), engine.artifacts().len());
    let out_t3 = reloaded.run_f32(&[&vx]).unwrap()[0].clone();

    assert!(max_abs_diff(&out_t0, &out_t1) < 2e-5);
    assert_eq!(out_t1, out_t2);
    assert_eq!(out_t2, out_t3, "Tier 3 reloaded SYNPAOT3 output must be bit-identical to Tier 1/2");

    // Integrity check: corrupting 1 byte must fail checksum verification!
    let mid = frozen_bytes.len() / 2;
    frozen_bytes[mid] ^= 0xFF;
    assert!(TieredJitEngine::load_frozen_aot_v3(ctx, &frozen_bytes).is_err());
}

#[test]
fn j4_looped_graph_runner_fixed_point_convergence_ouro_style() {
    let ctx = ComputeContext::cpu(2).unwrap();
    let n = 64usize;

    // Contractive Looped Transformer / Ouro-style iteration:
    // `h_{k+1} = 0.5 * h_k + 0.5 * tanh(x_inj)` -> unique fixed point `h* = tanh(x_inj)`!
    let mut gb = GraphBuilder::new();
    let h_in = gb.input(&[n as i64], ScalarDType::F32).unwrap();
    let x_inj = gb.input(&[n as i64], ScalarDType::F32).unwrap();
    let half_h = gb.scale(h_in, 0.5).unwrap();
    let t_x = gb.activation(x_inj, ActivationOp::Tanh).unwrap();
    let half_t = gb.scale(t_x, 0.5).unwrap();
    let h_next = gb.add(half_h, half_t).unwrap();
    gb.set_outputs(&[h_next]);
    let graph = gb.build().unwrap();

    let body = GraphExecutor::compile_jit(ctx, graph, FusionPolicy::default()).unwrap();
    assert_eq!(body.pass_report().opt_live_ops, 1);

    let runner = LoopedGraphRunner::new(body, 0, 0);
    let h0 = det_vec(n, 901, -3.0, 3.0);
    let vx = det_vec(n, 902, -2.0, 2.0);
    let report = runner.run_loop(&h0, &[(1, &vx)], 40, Some(1e-5)).unwrap();

    assert!(report.converged, "expected fixed-point convergence before 40 steps");
    assert!(report.steps_executed < 40, "expected early exit, ran {}", report.steps_executed);
    let expected: Vec<f32> = vx.iter().map(|&v| v.tanh()).collect();
    assert!(
        max_abs_diff(&report.final_state, &expected) < 3e-5,
        "Looped fixed point mismatch: {}",
        max_abs_diff(&report.final_state, &expected)
    );
}
