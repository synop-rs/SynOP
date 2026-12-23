//! Phase J1 + J2 Comprehensive CPU-Only Native x86_64 AVX2+FMA W^X JIT Verification & Benchmark Suite.
//! Runs 100% on host CPU with zero CUDA dependencies (`CUDA_VISIBLE_DEVICES=`).

use std::sync::{Arc, RwLock};

static JIT_CACHE_TEST_LOCK: RwLock<()> = RwLock::new(());
use std::time::Instant;

use synop_compute::{ActivationOp, ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_graph::{
    CpuJitKernelCache, FusedMicroOp, FusedRegionIr, FusedRegionKind, FusionPolicy, GraphBuilder,
    GraphExecutor, PointsToAliasDb, SynopModelContainer, build_mse_backward_graph,
    emit_x86_64_avx2_kernel, optimize_graph_general, MemoryPlanner,
};
use synop_hal::{CpuCompiledKernel, DeviceKind, KernelSpec};

fn deterministic_vec(len: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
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

fn max_rel_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs() / (x.abs().max(y.abs()).max(1e-3)))
        .fold(0.0f32, f32::max)
}

#[test]
fn l0_cpu_wx_jit_compile_and_seal_verification() {
    let _g = JIT_CACHE_TEST_LOCK.read().unwrap();
    let ctx = ComputeContext::cpu(8).expect("cpu ctx");
    if !CpuJitKernelCache::host_supports_native_jit() {
        // Non-SysV/non-AVX2 hosts (e.g., Windows Win64 ABI or macOS Apple Silicon):
        // still verify OS-native W^X page allocation & RX sealing directly.
        let wx = synop_hal::WxCodeBuffer::from_machine_code(
            ctx.device_handle(),
            &[0xC3u8; 16],
        )
        .expect("WxCodeBuffer OS-native RW->RX sealing must succeed on Linux/macOS/Windows");
        assert!(wx.is_sealed_exec());
        assert_eq!(wx.code_len(), 16);
        return;
    }

    // Emit a tiny 1D fused FMA kernel: out = a * b + c
    let region = FusedRegionIr {
        kind: FusedRegionKind::Elementwise1D { total_elems: 37 },
        external_inputs: vec![
            synop_graph::ValueId(0),
            synop_graph::ValueId(1),
            synop_graph::ValueId(2),
        ],
        input_broadcast_last_dim: vec![false, false, false],
        num_outputs: 1,
        num_vregs: 4,
        ops: vec![
            FusedMicroOp::LoadInput {
                dst: 0,
                in_idx: 0,
                broadcast_last_dim: false,
            },
            FusedMicroOp::LoadInput {
                dst: 1,
                in_idx: 1,
                broadcast_last_dim: false,
            },
            FusedMicroOp::LoadInput {
                dst: 2,
                in_idx: 2,
                broadcast_last_dim: false,
            },
            FusedMicroOp::Fma {
                dst: 3,
                a: 0,
                b: 1,
                c: 2,
            },
            FusedMicroOp::StoreOutput { out_idx: 0, src: 3 },
        ],
        fused_node_count: 2,
    };

    let code = emit_x86_64_avx2_kernel(&region).expect("emit x86_64 avx2");
    assert!(!code.is_empty());
    let spec = KernelSpec::new(
        "test_wx_fma",
        "test_wx_fma",
        DeviceKind::CPU,
        KernelSpec::FMT_CPU_JIT_WX,
        &code,
    );
    let compiled = ctx.device().compile_kernel(&spec).expect("compile W^X");
    let ck = compiled
        .downcast_ref::<CpuCompiledKernel>()
        .expect("CpuCompiledKernel downcast");
    assert!(ck.is_wx_jit());
    assert_eq!(ck.code_len(), code.len());
    assert!(ck.mapped_len() >= 4096 && ck.mapped_len() % 4096 == 0);

    // Execute via CpuJitKernelCache on odd length 37 (4 full 8-wide vectors + 5 scalar tail).
    let a = deterministic_vec(37, 1, -2.0, 2.0);
    let b = deterministic_vec(37, 2, -2.0, 2.0);
    let c = deterministic_vec(37, 3, -2.0, 2.0);
    let ta = DenseTensor::from_f32_slice(&ctx, &[37], &a).unwrap();
    let tb = DenseTensor::from_f32_slice(&ctx, &[37], &b).unwrap();
    let tc = DenseTensor::from_f32_slice(&ctx, &[37], &c).unwrap();
    let tout = DenseTensor::zeros_f32(&ctx, &[37]).unwrap();

    let used_jit = CpuJitKernelCache::global()
        .execute_region(&ctx, &region, &[&ta, &tb, &tc], &[&tout], false)
        .unwrap();
    assert!(used_jit);

    let got = tout.to_f32_vec(&ctx).unwrap();
    let expected: Vec<f32> = (0..37).map(|i| a[i].mul_add(b[i], c[i])).collect();
    assert!(
        max_abs_diff(&got, &expected) < 1e-6,
        "FMA mismatch: max_diff={}",
        max_abs_diff(&got, &expected)
    );
}

#[test]
fn j1_j2_exhaustive_ops_and_tails_parity() {
    let _g = JIT_CACHE_TEST_LOCK.read().unwrap();
    let ctx = ComputeContext::cpu(8).expect("cpu ctx");

    // Test every tricky length: pure scalar tail (1, 7), exact vector (8, 64), mixed (13, 131).
    for &n in &[1usize, 7, 8, 13, 64, 131] {
        let mut gb = GraphBuilder::new();
        let x = gb.input(&[n as i64], ScalarDType::F32).unwrap();
        let y = gb.input(&[n as i64], ScalarDType::F32).unwrap();
        let g = gb.input(&[n as i64], ScalarDType::F32).unwrap();

        // Chain exercising Add, Mul, FMA rewrite, Sub, Div, Scale, AddConst, Neg, Abs,
        // Sqrt, Rsqrt, Exp, Relu, Sigmoid, Silu, Tanh, Gelu, Softcap, Clamp, SwiGlu, GatedResidualMix!
        let m1 = gb.mul(x, y).unwrap();
        let fma1 = gb.add(m1, g).unwrap(); // triggers algebraic Mul+Add -> Fma rewrite!
        let sc = gb.scale(fma1, 0.25).unwrap();
        let ac = gb.add_const(sc, 0.1).unwrap();
        let sub1 = gb.sub(ac, x).unwrap();
        let abs1 = gb.abs(sub1).unwrap();
        let pos = gb.add_const(abs1, 0.5).unwrap();
        let sq = gb.sqrt(pos).unwrap();
        let rsq = gb.rsqrt(pos, 1e-5).unwrap();
        let div1 = gb.div(sq, pos).unwrap();
        let neg1 = gb.neg(div1).unwrap();
        let ex = gb.exp(sc).unwrap();
        let cl = gb.clamp(ex, 0.05, 5.0).unwrap();
        let r_act = gb.activation(sub1, ActivationOp::Relu).unwrap();
        let s_act = gb.activation(sub1, ActivationOp::Sigmoid).unwrap();
        let si_act = gb.activation(sub1, ActivationOp::Silu).unwrap();
        let t_act = gb.activation(sub1, ActivationOp::Tanh).unwrap();
        let g_act = gb.activation(sub1, ActivationOp::Gelu).unwrap();
        let cap = gb.softcap(fma1, 30.0).unwrap();
        let swi = gb.swiglu(g_act, cl).unwrap();
        let mix = gb.gated_residual_mix(swi, cap, t_act).unwrap();

        let sum1 = gb.add(mix, r_act).unwrap();
        let sum2 = gb.add(sum1, s_act).unwrap();
        let sum3 = gb.add(sum2, si_act).unwrap();
        let sum4 = gb.add(sum3, rsq).unwrap();
        let out = gb.add(sum4, neg1).unwrap();
        gb.set_outputs(&[out]);
        let graph = gb.build().unwrap();

        let vx = deterministic_vec(n, 10 + n as u64, -4.0, 4.0);
        let vy = deterministic_vec(n, 20 + n as u64, -3.0, 3.0);
        let vg = deterministic_vec(n, 30 + n as u64, -2.0, 2.0);

        // 1. Unfused Eager Baseline
        let eager = GraphExecutor::compile(Arc::clone(&ctx), graph.clone(), false).unwrap();
        eager.set_input_f32(0, &vx).unwrap();
        eager.set_input_f32(1, &vy).unwrap();
        eager.set_input_f32(2, &vg).unwrap();
        eager.execute().unwrap();
        let ref_out = eager.read_output_f32(0).unwrap();

        // 2. Generalized DAG Fusion + Native x86_64 AVX2+FMA W^X JIT
        let jit = GraphExecutor::compile_jit(
            Arc::clone(&ctx),
            graph.clone(),
            FusionPolicy::default(),
        )
        .unwrap();
        assert_eq!(jit.pass_report().general_fusion.regions_created, 1);
        assert_eq!(jit.pass_report().opt_live_ops, 1);
        assert!(jit.pass_report().general_fusion.fma_rewrites >= 1);
        if CpuJitKernelCache::host_supports_native_jit() {
            assert_eq!(jit.jit_kernel_infos().len(), 1);
            assert!(jit.jit_kernel_infos()[0].used_native_avx2);
            // Linear-scan vreg coloring compresses 26-op DAG well below raw op count!
            assert!(
                jit.jit_kernel_infos()[0].num_vregs < 18,
                "expected compact_vregs to compress 26-op DAG, got {} vregs",
                jit.jit_kernel_infos()[0].num_vregs
            );
        }

        jit.set_input_f32(0, &vx).unwrap();
        jit.set_input_f32(1, &vy).unwrap();
        jit.set_input_f32(2, &vg).unwrap();
        jit.execute().unwrap();
        let jit_out = jit.read_output_f32(0).unwrap();

        let rel = max_rel_err(&ref_out, &jit_out);
        let abs = max_abs_diff(&ref_out, &jit_out);
        assert!(
            rel < 1e-5 && abs < 1e-5,
            "n={n}: AVX2 JIT vs Eager mismatch: max_rel={rel:.3e}, max_abs={abs:.3e}"
        );
    }
}

#[test]
fn j2_heavy_register_spill_wide_diamond() {
    let _g = JIT_CACHE_TEST_LOCK.read().unwrap();
    let ctx = ComputeContext::cpu(4).expect("cpu ctx");
    let n = 73usize; // odd length: 9 AVX2 vectors + 1 scalar tail
    let mut gb = GraphBuilder::new();
    let x = gb.input(&[n as i64], ScalarDType::F32).unwrap();

    // Create 16 simultaneously live parallel branches -> forces > 11 live vregs -> stack spilling!
    let mut branches = Vec::new();
    for k in 0..16 {
        let s = gb.scale(x, 0.1 * (k as f32 + 1.0)).unwrap();
        let b = gb.add_const(s, -0.5 + 0.07 * (k as f32)).unwrap();
        let act = if k % 2 == 0 {
            gb.activation(b, ActivationOp::Silu).unwrap()
        } else {
            gb.activation(b, ActivationOp::Tanh).unwrap()
        };
        branches.push(act);
    }
    // Export ALL 16 branches (or sum them at the end so all 16 are simultaneously live).
    let mut acc = branches[0];
    for &b in &branches[1..] {
        acc = gb.add(acc, b).unwrap();
    }
    let mut outs = vec![acc];
    outs.extend_from_slice(&branches);
    gb.set_outputs(&outs);
    let graph = gb.build().unwrap();

    let vx = deterministic_vec(n, 999, -2.5, 2.5);
    let eager = GraphExecutor::compile(Arc::clone(&ctx), graph.clone(), false).unwrap();
    eager.set_input_f32(0, &vx).unwrap();
    eager.execute().unwrap();

    let jit = GraphExecutor::compile_jit(Arc::clone(&ctx), graph, FusionPolicy::default()).unwrap();
    if CpuJitKernelCache::host_supports_native_jit() {
        assert_eq!(jit.jit_kernel_infos().len(), 1);
        assert!(
            jit.jit_kernel_infos()[0].spill_slots >= 4,
            "expected >= 4 stack spill slots in 16-branch wide diamond, got {}",
            jit.jit_kernel_infos()[0].spill_slots
        );
    }
    jit.set_input_f32(0, &vx).unwrap();
    jit.execute().unwrap();

    for out_idx in 0..outs.len() {
        let r = eager.read_output_f32(out_idx).unwrap();
        let j = jit.read_output_f32(out_idx).unwrap();
        assert!(
            max_abs_diff(&r, &j) < 1e-5,
            "wide diamond out_idx={out_idx} mismatch: {}",
            max_abs_diff(&r, &j)
        );
    }
}

#[test]
fn j1_j2_multi_output_row_rmsnorm_fused_with_odd_cols() {
    let _g = JIT_CACHE_TEST_LOCK.read().unwrap();
    let ctx = ComputeContext::cpu(8).expect("cpu ctx");

    for &(rows, cols) in &[(7usize, 13usize), (19, 67), (32, 256)] {
        let mut gb = GraphBuilder::new();
        let a = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
        let b = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
        let gate = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
        let w = gb.input(&[cols as i64], ScalarDType::F32).unwrap();
        let bias = gb.input(&[cols as i64], ScalarDType::F32).unwrap();

        // Pre-barrier: GatedResidualMix (saved as external skip output `res`!)
        let res = gb.gated_residual_mix(a, b, gate).unwrap();
        // Barrier: RmsNorm(res, w, 1e-5)
        let norm = gb.rmsnorm(res, w, 1e-5).unwrap();
        // Post-barrier: AddBias -> Scale -> Softcap -> SiLU -> Clamp
        let biased = gb.add_bias(norm, bias, 1).unwrap();
        let scaled = gb.scale(biased, 1.5).unwrap();
        let capped = gb.softcap(scaled, 20.0).unwrap();
        let act = gb.activation(capped, ActivationOp::Silu).unwrap();
        let out = gb.clamp(act, -10.0, 10.0).unwrap();

        // Multi-output graph: exports BOTH pre-barrier residual `res` AND post-barrier `out`!
        gb.set_outputs(&[res, out]);
        let graph = gb.build().unwrap();

        let va = deterministic_vec(rows * cols, 101, -2.0, 2.0);
        let vb = deterministic_vec(rows * cols, 102, -2.0, 2.0);
        let vg = deterministic_vec(rows * cols, 103, -2.0, 2.0);
        let vw = deterministic_vec(cols, 104, 0.5, 1.5);
        let vbias = deterministic_vec(cols, 105, -0.5, 0.5);

        let eager = GraphExecutor::compile(Arc::clone(&ctx), graph.clone(), false).unwrap();
        for (i, d) in [&va, &vb, &vg, &vw, &vbias].iter().enumerate() {
            eager.set_input_f32(i, d).unwrap();
        }
        eager.execute().unwrap();
        let ref_res = eager.read_output_f32(0).unwrap();
        let ref_out = eager.read_output_f32(1).unwrap();

        let jit = GraphExecutor::compile_jit(
            Arc::clone(&ctx),
            graph.clone(),
            FusionPolicy::default(),
        )
        .unwrap();
        assert_eq!(jit.pass_report().general_fusion.rmsnorm_fused_regions, 1);
        assert_eq!(jit.pass_report().opt_live_ops, 1);
        assert_eq!(jit.pass_report().orig_live_ops, 7);
        assert_eq!(jit.memory_plan().slots.len(), 0); // ZERO intermediate slots needed!

        for (i, d) in [&va, &vb, &vg, &vw, &vbias].iter().enumerate() {
            jit.set_input_f32(i, d).unwrap();
        }
        jit.execute().unwrap();
        let jit_res = jit.read_output_f32(0).unwrap();
        let jit_out = jit.read_output_f32(1).unwrap();

        assert!(
            max_abs_diff(&ref_res, &jit_res) < 1e-5,
            "({rows}x{cols}) skip residual mismatch: {}",
            max_abs_diff(&ref_res, &jit_res)
        );
        assert!(
            max_abs_diff(&ref_out, &jit_out) < 2e-5,
            "({rows}x{cols}) post-rmsnorm chain mismatch: {}",
            max_abs_diff(&ref_out, &jit_out)
        );
    }
}

#[test]
fn j1_j2_autodiff_activation_bwd_and_convexity_acyclicity() {
    let _g = JIT_CACHE_TEST_LOCK.read().unwrap();
    let ctx = ComputeContext::cpu(8).expect("cpu ctx");

    // Test all 5 ActivationBwd variants fused with residual + MatMul barrier (tests convexity!).
    for &act_op in &[
        ActivationOp::Relu,
        ActivationOp::Gelu,
        ActivationOp::Silu,
        ActivationOp::Sigmoid,
        ActivationOp::Tanh,
    ] {
        let (rows, dim) = (11usize, 19usize);
        let mut gb = GraphBuilder::new();
        let x = gb.input(&[rows as i64, dim as i64], ScalarDType::F32).unwrap();
        let target = gb.input(&[rows as i64, dim as i64], ScalarDType::F32).unwrap();
        let w1 = gb
            .param(
                "w1",
                DenseTensor::from_f32_slice(&ctx, &[dim as i64, dim as i64], &deterministic_vec(dim * dim, 201, -0.3, 0.3)).unwrap(),
            )
            .unwrap();
        let b1 = gb
            .param(
                "b1",
                DenseTensor::from_f32_slice(&ctx, &[dim as i64], &deterministic_vec(dim, 202, -0.2, 0.2)).unwrap(),
            )
            .unwrap();

        // Diamond with non-fusable MatMul in the middle: tests convexity guard!
        let pre = gb.scale(x, 0.8).unwrap();
        let mm = gb.matmul(pre, w1, true).unwrap();
        let bi = gb.add_bias(mm, b1, 1).unwrap();
        let act = gb.activation(bi, act_op).unwrap();
        let pred = gb.add(act, pre).unwrap(); // skip around MatMul!
        gb.set_outputs(&[pred]);
        let fwd = gb.build().unwrap();

        let grad_res = build_mse_backward_graph(&fwd, pred, target, false).unwrap();

        let vx = deterministic_vec(rows * dim, 301, -1.5, 1.5);
        let vt = deterministic_vec(rows * dim, 302, -1.0, 1.0);

        let eager = GraphExecutor::compile(Arc::clone(&ctx), grad_res.graph.clone(), false).unwrap();
        eager.set_input_f32(0, &vx).unwrap();
        eager.set_input_f32(1, &vt).unwrap();
        eager.execute().unwrap();

        let jit = GraphExecutor::compile_jit(
            Arc::clone(&ctx),
            grad_res.graph.clone(),
            FusionPolicy {
                wrap_single_jittable: true,
                ..FusionPolicy::default()
            },
        )
        .unwrap();
        assert!(jit.pass_report().general_fusion.regions_created >= 1);

        jit.set_input_f32(0, &vx).unwrap();
        jit.set_input_f32(1, &vt).unwrap();
        jit.execute().unwrap();

        for out_idx in 0..grad_res.graph.outputs.len() {
            let r = eager.read_output_f32(out_idx).unwrap();
            let j = jit.read_output_f32(out_idx).unwrap();
            let err = max_abs_diff(&r, &j);
            assert!(
                err < 2e-5,
                "act={act_op:?} out_idx={out_idx} mismatch: max_abs={err:.3e}"
            );
        }
    }
}

#[test]
fn j1_j2_cross_layer_fingerprint_dedup_and_aot_roundtrip() {
    let _g = JIT_CACHE_TEST_LOCK.write().unwrap();
    let ctx = ComputeContext::cpu(8).expect("cpu ctx");
    CpuJitKernelCache::global().clear();

    // 4 identical Transformer layers (Fused Pre-Norm+Bias+SiLU -> MatMul) sharing the exact
    // same fused kernel structure -> must compile ONCE and reuse across all 4 layers!
    let (rows, cols) = (16usize, 64usize);
    let mut gb = GraphBuilder::new();
    let x0 = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
    let mut cur = x0;
    for l in 0..4 {
        let w = gb
            .param(
                format!("rms_w_{l}"),
                DenseTensor::from_f32_slice(&ctx, &[cols as i64], &deterministic_vec(cols, 400 + l, 0.8, 1.2)).unwrap(),
            )
            .unwrap();
        let b = gb
            .param(
                format!("bias_{l}"),
                DenseTensor::from_f32_slice(&ctx, &[cols as i64], &deterministic_vec(cols, 500 + l, -0.1, 0.1)).unwrap(),
            )
            .unwrap();
        let proj = gb
            .param(
                format!("proj_{l}"),
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[cols as i64, cols as i64],
                    &deterministic_vec(cols * cols, 550 + l, -0.15, 0.15),
                )
                .unwrap(),
            )
            .unwrap();
        let s = gb.scale(cur, 0.95).unwrap();
        let added = gb.add(cur, s).unwrap();
        let normed = gb.rmsnorm(added, w, 1e-5).unwrap();
        let bi = gb.add_bias(normed, b, 1).unwrap();
        let act = gb.activation(bi, ActivationOp::Silu).unwrap();
        cur = gb.matmul(act, proj, true).unwrap();
    }
    gb.set_outputs(&[cur]);
    let mut graph = gb.build().unwrap();

    // Run general fusion and verify PointsToAliasDb proves zero WAW/WAR hazards.
    let rep = optimize_graph_general(&mut graph, FusionPolicy::default());
    assert_eq!(rep.general_fusion.rmsnorm_fused_regions, 4);
    assert_eq!(rep.opt_live_ops, 8); // 24 ops -> 4 FusedRegions + 4 MatMuls!
    let plan = MemoryPlanner::plan(&graph);
    let alias = PointsToAliasDb::analyze(&graph, &plan).unwrap();
    assert_eq!(alias.hazard_count, 0);

    // Save optimized graph containing `IrOp::FusedRegion` into `SynopModelContainer` and reload!
    let blob = SynopModelContainer::save_bytes(&graph, &ctx).unwrap();
    let reloaded = SynopModelContainer::load_bytes(&blob, &ctx).unwrap();

    let vx = deterministic_vec(rows * cols, 601, -1.0, 1.0);
    let cache_before = CpuJitKernelCache::global().len();
    let exec_orig = GraphExecutor::compile_jit(Arc::clone(&ctx), graph, FusionPolicy::default()).unwrap();
    // All 4 fused layers share the exact same structural fingerprint -> at most 1 new cached W^X kernel!
    let cache_after = CpuJitKernelCache::global().len();
    assert!(
        cache_after <= cache_before + 1,
        "4 identical fused layers should dedup to <=1 new kernel (before={cache_before}, after={cache_after})"
    );

    let exec_reloaded =
        GraphExecutor::compile_jit(Arc::clone(&ctx), reloaded, FusionPolicy::default()).unwrap();
    assert_eq!(
        CpuJitKernelCache::global().len(),
        cache_after,
        "reloaded AOT graph must hit the exact same cached W^X kernel"
    );

    exec_orig.set_input_f32(0, &vx).unwrap();
    exec_orig.execute().unwrap();
    let out_orig = exec_orig.read_output_f32(0).unwrap();

    exec_reloaded.set_input_f32(0, &vx).unwrap();
    exec_reloaded.execute().unwrap();
    let out_reloaded = exec_reloaded.read_output_f32(0).unwrap();

    assert_eq!(out_orig, out_reloaded, "AOT FusedRegion roundtrip must be bit-identical");
}

#[test]
fn j1_j2_cpu_benchmark_eager_vs_interpreter_vs_native_avx2_jit() {
    let _g = JIT_CACHE_TEST_LOCK.read().unwrap();
    let ctx = ComputeContext::cpu(8).expect("cpu ctx");

    // Realistic LLM hidden state slice: 512 tokens x 1024 dim = 524,288 f32 (2 MiB / tensor).
    // 10-op Frontier Block:
    //   GatedResidualMix -> RmsNorm -> AddBias -> Scale -> Softcap -> SwiGlu(gate=cap, up=scaled) -> Clamp -> AddConst
    let (rows, cols) = (512usize, 1024usize);
    let n = rows * cols;
    let mut gb = GraphBuilder::new();
    let h = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
    let fx = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
    let gate_raw = gb.input(&[rows as i64, cols as i64], ScalarDType::F32).unwrap();
    let w = gb.input(&[cols as i64], ScalarDType::F32).unwrap();
    let bias = gb.input(&[cols as i64], ScalarDType::F32).unwrap();

    let res = gb.gated_residual_mix(h, fx, gate_raw).unwrap();
    let norm = gb.rmsnorm(res, w, 1e-5).unwrap();
    let bi = gb.add_bias(norm, bias, 1).unwrap();
    let sc = gb.scale(bi, 1.25).unwrap();
    let cap = gb.softcap(sc, 30.0).unwrap();
    let swi = gb.swiglu(cap, sc).unwrap();
    let cl = gb.clamp(swi, -50.0, 50.0).unwrap();
    let out = gb.add_const(cl, 0.01).unwrap();
    gb.set_outputs(&[res, out]);
    let graph = gb.build().unwrap();

    let vh = deterministic_vec(n, 701, -1.5, 1.5);
    let vfx = deterministic_vec(n, 702, -1.5, 1.5);
    let vg = deterministic_vec(n, 703, -2.0, 2.0);
    let vw = deterministic_vec(cols, 704, 0.8, 1.2);
    let vbias = deterministic_vec(cols, 705, -0.2, 0.2);

    let eager = GraphExecutor::compile(Arc::clone(&ctx), graph.clone(), false).unwrap();
    let mut fused_interp =
        GraphExecutor::compile_jit(Arc::clone(&ctx), graph.clone(), FusionPolicy::default()).unwrap();
    fused_interp.set_native_jit_enabled(false);

    let mut jit_st =
        GraphExecutor::compile_jit(Arc::clone(&ctx), graph.clone(), FusionPolicy::default()).unwrap();
    jit_st.set_jit_parallel(false);

    let mut jit_mt =
        GraphExecutor::compile_jit(Arc::clone(&ctx), graph.clone(), FusionPolicy::default()).unwrap();
    jit_mt.set_jit_parallel(true);

    for exec in [&eager, &fused_interp, &jit_st, &jit_mt] {
        for (i, d) in [&vh, &vfx, &vg, &vw, &vbias].iter().enumerate() {
            exec.set_input_f32(i, d).unwrap();
        }
    }

    // Warmup + accuracy verification
    eager.execute().unwrap();
    fused_interp.execute().unwrap();
    jit_st.execute().unwrap();
    jit_mt.execute().unwrap();

    let ref_out = eager.read_output_f32(1).unwrap();
    let st_out = jit_st.read_output_f32(1).unwrap();
    let mt_out = jit_mt.read_output_f32(1).unwrap();
    let rel_st = max_rel_err(&ref_out, &st_out);
    let rel_mt = max_rel_err(&ref_out, &mt_out);
    assert!(rel_st < 5e-6, "ST JIT rel err too high: {rel_st:.3e}");
    assert!(rel_mt < 5e-6, "MT JIT rel err too high: {rel_mt:.3e}");
    assert_eq!(st_out, mt_out, "ST and MT JIT outputs must be bit-identical");

    let iters = 20;
    let bench = |e: &GraphExecutor| -> f64 {
        let t0 = Instant::now();
        for _ in 0..iters {
            e.execute().unwrap();
        }
        t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)
    };

    let us_eager = bench(&eager);
    let us_interp = bench(&fused_interp);
    let us_jit_st = bench(&jit_st);
    let us_jit_mt = bench(&jit_mt);

    if let Some(info) = jit_mt.jit_kernel_infos().first() {
        eprintln!(
            "\n[SynOP Phase J1+J2 CPU JIT Benchmark | 512x1024 Frontier 8-op Multi-Output Block]\n\
             - Ops: {} -> {} FusedRegion | Static temp slots: {} -> {}\n\
             - Native x86_64 AVX2+FMA W^X code: {} bytes (mapped {} bytes, {} vregs, {} spills)\n\
             - Max relative error (ST / MT): {:.3e} / {:.3e}\n\
             - Unfused Eager           : {:8.1} us/iter (1.00x)\n\
             - Fused Rust Interpreter  : {:8.1} us/iter ({:.2}x)\n\
             - Native AVX2+FMA JIT (1T): {:8.1} us/iter ({:.2}x)\n\
             - Native AVX2+FMA JIT (MT): {:8.1} us/iter ({:.2}x)\n",
            eager.pass_report().orig_live_ops,
            jit_mt.pass_report().opt_live_ops,
            eager.memory_plan().slots.len(),
            jit_mt.memory_plan().slots.len(),
            info.code_bytes,
            info.mapped_bytes,
            info.num_vregs,
            info.spill_slots,
            rel_st,
            rel_mt,
            us_eager,
            us_interp,
            us_eager / us_interp,
            us_jit_st,
            us_eager / us_jit_st,
            us_jit_mt,
            us_eager / us_jit_mt,
        );
    }
}
