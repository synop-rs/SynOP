//! Layer 3a JIT Compiler Deepening Live Suite (Classes `133`, `134`, `136`, `140`):
//! - Class 133: Pure-Rust `SymEngine` algebraic simplification, interval bounds & divisibility proofs
//! - Class 134: `PointsToAliasDb` live-interval & zero-WAW/WAR hazard verification
//! - Class 136: `GuardKey7Layer` & `SymbolicGuardCache` hit/miss & precision/adapter invalidation
//! - Class 140: Zero-Pickle `SynopModelContainer` AOT binary save on CPU -> reload & live run on RTX 6000 Ada!

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{ActivationOp, ComputeContext, DenseTensor};
use synop_dtype::ScalarDType;
use synop_hal::CudaDevice;
use synop_graph::{
    optimize_graph, GraphBuilder, GraphExecutor, GuardKey7Layer, MemoryPlanner, PointsToAliasDb,
    SymConstraint, SymEngine, SymExpr, SymbolicGuardCache, SynopModelContainer,
};

fn gpu_ctx() -> Arc<ComputeContext> {
    let dev = CudaDevice::open_device(0).expect("RTX 6000 Ada GPU 0 required");
    ComputeContext::cuda(dev, 2 * 1024 * 1024).expect("ComputeContext::cuda")
}

fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn test_133_sym_engine_canonical_simplification_bounds_and_divisibility_proofs() {
    let mut sym = SymEngine::new();
    let b = sym.new_var("B", 1, 1024);
    let s = sym.new_var("S", 16, 4096);
    let eb = SymExpr::var(b);
    let es = SymExpr::var(s);

    // Algebraic identities
    assert!(sym.prove_eq(&eb.clone().add(SymExpr::constant(0)), &eb));
    assert!(sym.prove_eq(&eb.clone().mul(SymExpr::constant(1)), &eb));
    assert!(sym.prove_eq(&eb.clone().mul(SymExpr::constant(0)), &SymExpr::constant(0)));
    assert!(sym.prove_eq(
        &eb.clone().mul(SymExpr::constant(8)).floor_div(SymExpr::constant(4)),
        &eb.clone().mul(SymExpr::constant(2))
    ));
    assert!(sym.prove_divisible(&eb.clone().mul(SymExpr::constant(8)), 4));

    // Bounds & constraint proof
    sym.add_constraint(SymConstraint::DivisibleBy(es.clone(), 16));
    assert!(sym.prove_ge(&eb.clone().mul(es.clone()), 16));
    assert!(sym.prove_divisible(&es, 8));

    let shape = [eb.clone(), es.clone(), SymExpr::constant(64)];
    let mut ok_bind = BTreeMap::new();
    ok_bind.insert(b, 4);
    ok_bind.insert(s, 128);
    assert!(sym.verify_guards(&ok_bind).unwrap());
    assert_eq!(sym.eval_shape(&shape, &ok_bind).unwrap(), vec![4, 128, 64]);

    // Violating divisibility guard (S = 17 not divisible by 16)
    let mut bad_bind = BTreeMap::new();
    bad_bind.insert(b, 4);
    bad_bind.insert(s, 17);
    assert!(!sym.verify_guards(&bad_bind).unwrap());
    println!("[L3a 133 SymEngine] algebraic simplification + interval bounds + divisibility guards verified!");
}

#[test]
fn test_134_136_140_alias_db_7layer_guard_cache_and_aot_container_cpu_to_rtx6000_ada() {
    let cpu = ComputeContext::cpu(2).unwrap();
    let gpu = gpu_ctx();

    // 1. Build a 2-layer Residual + RMSNorm + BiasAct MLP graph on CPU
    let w1_t = DenseTensor::from_f32_slice(&cpu, &[16, 32], &det_vec(16 * 32, 10, 0.25)).unwrap();
    let b1_t = DenseTensor::from_f32_slice(&cpu, &[32], &det_vec(32, 11, 0.1)).unwrap();
    let w2_t = DenseTensor::from_f32_slice(&cpu, &[32, 16], &det_vec(32 * 16, 12, 0.25)).unwrap();
    let b2_t = DenseTensor::from_f32_slice(&cpu, &[16], &det_vec(16, 13, 0.1)).unwrap();
    let rn_w = DenseTensor::from_f32_slice(&cpu, &[16], &vec![1.0; 16]).unwrap();

    let mut gb = GraphBuilder::new();
    let x_id = gb.input(&[8, 16], ScalarDType::F32).unwrap();
    let p_w1 = gb.param("w1", w1_t).unwrap();
    let p_b1 = gb.param("b1", b1_t).unwrap();
    let p_w2 = gb.param("w2", w2_t).unwrap();
    let p_b2 = gb.param("b2", b2_t).unwrap();
    let p_rn = gb.param("rn_w", rn_w).unwrap();

    let h1 = gb.matmul(x_id, p_w1, false).unwrap();
    let h1b = gb.add_bias(h1, p_b1, 1).unwrap();
    let h1a = gb.activation(h1b, ActivationOp::Silu).unwrap();
    let h2 = gb.matmul(h1a, p_w2, false).unwrap();
    let h2b = gb.add_bias(h2, p_b2, 1).unwrap();
    let res = gb.add(x_id, h2b).unwrap();
    let out = gb.rmsnorm(res, p_rn, 1e-5).unwrap();
    gb.set_outputs(&[out]);
    let mut graph = gb.build().unwrap();

    let report = optimize_graph(&mut graph);
    assert!(
        report.fused_add_rmsnorm + report.fused_bias_act >= 2,
        "expected FusedBiasAct + FusedAddRmsNorm fusions"
    );

    // 2. Class 134 PointsToAliasDb: prove ZERO WAW/WAR slot-overlap hazards!
    let plan = MemoryPlanner::plan(&graph);
    let alias_db = PointsToAliasDb::analyze(&graph, &plan).unwrap();
    alias_db.verify_hazard_free().unwrap();

    // 3. Class 140 SynopModelContainer: serialize optimized graph + weights on CPU -> reload onto RTX 6000 Ada!
    let aot_bytes = SynopModelContainer::save_bytes(&graph, &cpu).unwrap();
    // Tampered checksum MUST be rejected
    let mut corrupted = aot_bytes.clone();
    corrupted[16] ^= 0xFF;
    assert!(SynopModelContainer::load_bytes(&corrupted, &gpu).is_err());

    let gpu_graph = SynopModelContainer::load_bytes(&aot_bytes, &gpu).unwrap();

    // 4. Class 136 SymbolicGuardCache (7-Layer GuardKey) managing compiled CPU & GPU GraphExecutors
    let cache = SymbolicGuardCache::new();
    let key_cpu = GuardKey7Layer {
        topology_fp: 0x1122_3344,
        input_shapes: vec![vec![8, 16]],
        input_dtypes: vec![ScalarDType::F32],
        device: cpu.device().handle(),
        precision_epoch: 1,
        adapter_tag: 0,
        sym_guard_digest: 0xAA,
    };
    let key_gpu = GuardKey7Layer {
        device: gpu.device().handle(),
        ..key_cpu.clone()
    };

    let x_raw = det_vec(8 * 16, 99, 1.0);
    let exec_cpu = cache
        .get_or_compile(key_cpu.clone(), || {
            GraphExecutor::compile(Arc::clone(&cpu), graph.clone(), false)
        })
        .unwrap();
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);
    // Second lookup MUST hit cache!
    let _exec_cpu_hit = cache
        .get_or_compile(key_cpu.clone(), || unreachable!("must hit cache"))
        .unwrap();
    assert_eq!(cache.hits(), 1);

    let exec_gpu = cache
        .get_or_compile(key_gpu.clone(), || {
            let mut ex = GraphExecutor::compile(Arc::clone(&gpu), gpu_graph.clone(), false)?;
            ex.capture_cuda_graph()?;
            Ok(ex)
        })
        .unwrap();

    // Run CPU executor vs AOT-reloaded RTX 6000 Ada CUDA-Graph executor!
    let y_cpu = {
        let ex = exec_cpu.lock().unwrap();
        ex.set_input_f32(0, &x_raw).unwrap();
        ex.execute().unwrap();
        ex.read_output_f32(0).unwrap()
    };
    let y_gpu = {
        let ex = exec_gpu.lock().unwrap();
        ex.set_input_f32(0, &x_raw).unwrap();
        ex.execute().unwrap();
        ex.read_output_f32(0).unwrap()
    };
    let aot_diff = max_diff(&y_cpu, &y_gpu);
    assert!(aot_diff < 1e-5, "CPU vs AOT-reloaded RTX 6000 Ada diff={aot_diff:e}");

    // Precision epoch invalidation evicts both entries
    let evicted = cache.invalidate_precision_epoch(1);
    assert_eq!(evicted, 2);
    assert!(cache.is_empty());

    println!(
        "[L3a 134/136/140 JIT+AOT CPU->RTX 6000 Ada] AliasDB hazards=0 ({} intervals) | GuardCache hits={} misses={} | AOT {}B CPU->GPU CUgraphExec diff={aot_diff:e}",
        alias_db.intervals.len(),
        cache.hits(),
        cache.misses(),
        aot_bytes.len()
    );

    gpu.allocator().empty_cache();
}

#[test]
fn test_p0_p2_sym_mod_regression_and_full_llm_aot_embedding_rope_sdpa_gpu() {
    // 1. P0 Regression: `(3 * S) % 4` MUST keep variable `S` (not overwrite with `Const(1)`!)
    let mut sym = SymEngine::new();
    let s = sym.new_var("S", 1, 1024);
    let expr = SymExpr::constant(3).mul(SymExpr::var(s)).rem(SymExpr::constant(4));
    for sv in [1i64, 2, 3, 4, 5, 7] {
        let mut bind = BTreeMap::new();
        bind.insert(s, sv);
        assert_eq!(
            expr.eval(&bind).unwrap(),
            (3 * sv).rem_euclid(4),
            "P0 SymExpr::Mod regression failed for S={sv}"
        );
    }

    // 2. P2: Full LLM Transformer Block AOT (`Embedding` + `Rope` + `CausalSdpa` + `SwiGlu` + `RmsNorm`)
    //    serialized on CPU -> reloaded onto RTX 6000 Ada -> live execution parity!
    let cpu = ComputeContext::cpu(2).unwrap();
    let gpu = gpu_ctx();
    let (seq, vocab, d_model, heads, head_dim) = (4i64, 32i64, 16i64, 2usize, 8usize);

    let mut gb = GraphBuilder::new();
    let ids = gb.input(&[seq], ScalarDType::U32).unwrap();
    let emb_w = gb
        .param(
            "emb",
            DenseTensor::from_f32_slice(&cpu, &[vocab, d_model], &det_vec((vocab * d_model) as usize, 1, 0.3)).unwrap(),
        )
        .unwrap();
    let wq = gb
        .param(
            "wq",
            DenseTensor::from_f32_slice(&cpu, &[d_model, d_model], &det_vec((d_model * d_model) as usize, 2, 0.25)).unwrap(),
        )
        .unwrap();
    let wk = gb
        .param(
            "wk",
            DenseTensor::from_f32_slice(&cpu, &[d_model, d_model], &det_vec((d_model * d_model) as usize, 3, 0.25)).unwrap(),
        )
        .unwrap();
    let wv = gb
        .param(
            "wv",
            DenseTensor::from_f32_slice(&cpu, &[d_model, d_model], &det_vec((d_model * d_model) as usize, 4, 0.25)).unwrap(),
        )
        .unwrap();
    let rn_w = gb
        .param("rn", DenseTensor::from_f32_slice(&cpu, &[d_model], &vec![1.0; d_model as usize]).unwrap())
        .unwrap();

    let h = gb.embedding(emb_w, ids).unwrap();
    let q_raw = gb.matmul(h, wq, false).unwrap();
    let q = gb.rope(q_raw, heads, head_dim, 10_000.0).unwrap();
    let k_raw = gb.matmul(h, wk, false).unwrap();
    let k = gb.rope(k_raw, heads, head_dim, 10_000.0).unwrap();
    let v = gb.matmul(h, wv, false).unwrap();
    let attn = gb.causal_sdpa(q, k, v, heads, head_dim).unwrap();
    let res = gb.add(h, attn).unwrap();
    let gated = gb.swiglu(res, res).unwrap();
    let out = gb.rmsnorm(gated, rn_w, 1e-5).unwrap();
    gb.set_outputs(&[out]);
    let mut cpu_graph = gb.build().unwrap();
    let _ = optimize_graph(&mut cpu_graph);

    let llm_aot_bytes = SynopModelContainer::save_bytes(&cpu_graph, &cpu).unwrap();
    let gpu_graph = SynopModelContainer::load_bytes(&llm_aot_bytes, &gpu).unwrap();

    let ex_cpu = GraphExecutor::compile(Arc::clone(&cpu), cpu_graph, false).unwrap();
    let ex_gpu = GraphExecutor::compile(Arc::clone(&gpu), gpu_graph, false).unwrap();

    let tok_ids = [1u32, 5, 12, 27];
    ex_cpu.set_input_u32(0, &tok_ids).unwrap();
    ex_cpu.execute().unwrap();
    let y_cpu = ex_cpu.read_output_f32(0).unwrap();

    ex_gpu.set_input_u32(0, &tok_ids).unwrap();
    ex_gpu.execute().unwrap();
    let y_gpu = ex_gpu.read_output_f32(0).unwrap();

    let diff = max_diff(&y_cpu, &y_gpu);
    println!(
        "[L3a Graph Audit Regressions] P0 SymExpr::Mod OK | Full LLM AOT (Emb+RoPE+CausalSDPA+SwiGLU+RMSNorm, {}B) CPU->RTX 6000 Ada diff={diff:e}",
        llm_aot_bytes.len()
    );
    assert!(diff < 1e-5);

    gpu.allocator().empty_cache();
}
