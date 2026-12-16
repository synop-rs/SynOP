import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { Tensor, compute, dist, graph } from "../src/index.js";

function assertClose(actual: number, expected: number, tol = 1e-4, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg ?? "value"}: expected ${expected} ± ${tol}, got ${actual}`,
  );
}

describe("Layer 1: synop-compute", () => {
  it("runs Philox Generator, dtype promotion, FlashAttention dispatch & kernel catalog", () => {
    assert.equal(compute.promoteDtypes("f16", "f32"), "float32");
    assert.ok(compute.resolveFlashAttnVersion(9, 0).length > 0);
    const disp = compute.resolveDispatch();
    assert.ok(disp.mode.length > 0 && disp.route.length > 0);

    const cat = compute.kernelCatalog();
    assert.ok(cat.flashAttnTiledCudaSrcBytes > 1000);
    assert.ok(cat.audioVision3DCudaSrcBytes > 1000);

    const g1 = new compute.Generator(1234n);
    const g2 = new compute.Generator(1234n);
    using r1 = g1.randn([2, 4]);
    using r2 = g2.randn([2, 4]);
    assert.deepEqual(Array.from(r1.toFloat32Array()), Array.from(r2.toFloat32Array()));
    using u = g1.rand([4]);
    for (const v of u.toFloat32Array()) {
      assert.ok(v >= 0 && v <= 1);
    }
    using probs = Tensor.fromFloat32Array([0, 1, 0, 1], [4]);
    using bern = g1.bernoulli(probs);
    assert.deepEqual(Array.from(bern.toFloat32Array()), [0, 1, 0, 1]);
  });

  it("executes core tensor ops, norms, reductions, shape ops, conv & pooling", () => {
    using x = Tensor.fromFloat32Array([1, 2, 3, 4, 5, 6], [2, 3]);
    using w = Tensor.ones([3]);
    using b = Tensor.zeros([3]);

    using rn = compute.rmsnorm(x, w);
    assert.deepEqual(rn.shape, [2, 3]);
    using ln = compute.layernorm(x, w, b);
    assert.deepEqual(ln.shape, [2, 3]);

    using s1 = compute.sumDim(x, -1);
    assert.deepEqual(Array.from(s1.toFloat32Array()), [6, 15]);
    using m0 = compute.meanDim(x, 0);
    assert.deepEqual(Array.from(m0.toFloat32Array()), [2.5, 3.5, 4.5]);
    using cs = compute.cumsumDim(x, 1);
    assert.deepEqual(Array.from(cs.toFloat32Array()), [1, 3, 6, 4, 9, 15]);
    using sl = compute.sliceDim(x, 1, 1, 3);
    assert.deepEqual(Array.from(sl.toFloat32Array()), [2, 3, 5, 6]);
    using pm = compute.permuteNd(x, [1, 0]);
    assert.deepEqual(pm.shape, [3, 2]);
    using cat = compute.catDim([x, x], 0);
    assert.deepEqual(cat.shape, [4, 3]);
    using stk = compute.stackDim([x, x], 0);
    assert.deepEqual(stk.shape, [2, 2, 3]);
    const tk = compute.topkDim(x, 2, 1, true);
    using tkVals = tk.values;
    using tkIdx = tk.indices;
    assert.deepEqual(Array.from(tkVals.toFloat32Array()), [3, 2, 6, 5]);
    assert.equal(tkIdx.numel, 4);

    // Conv1d & AvgPool2d
    using sig = Tensor.fromFloat32Array([1, 2, 3, 4], [1, 1, 4]);
    using kw = Tensor.fromFloat32Array([1, 1], [1, 1, 2]);
    using c1 = compute.conv1d(sig, kw);
    assert.deepEqual(Array.from(c1.toFloat32Array()), [3, 5, 7]);

    using img = Tensor.fromFloat32Array([1, 2, 3, 4], [1, 1, 2, 2]);
    using ap = compute.avgPool2d(img, [2, 2]);
    assertClose(ap.toFloat32Array()[0]!, 2.5, 1e-5);
  });

  it("executes SDPA, FlashAttention dispatch, RoPE, SNN, Q4_0 linear, losses & fused AdamW", () => {
    using q = Tensor.fromFloat32Array([1, 0, 0, 1, 1, 0, 0, 1], [1, 1, 2, 4]);
    const sd = compute.sdpa(q, q, q, true);
    using sdOut = sd.output;
    using sdLse = sd.lse;
    assert.deepEqual(sdOut.shape, [1, 1, 2, 4]);
    assert.equal(sdLse.numel, 2);

    const fa = compute.flashAttnDispatch(q, q, q, 0.5, { isCausal: true });
    using faOut = fa.output;
    using faLse = fa.lse;
    assert.deepEqual(faOut.shape, [1, 1, 2, 4]);
    assert.ok(fa.providerName.length > 0);
    assert.equal(faLse.numel, 2);

    using ropeIn = Tensor.fromFloat32Array([1, 0, 0, 1], [1, 1, 1, 4]);
    using ropeOut = compute.rope(ropeIn, 0, 10000.0);
    assert.deepEqual(ropeOut.shape, [1, 1, 1, 4]);

    // SNN LIF & AELIF
    using cur = Tensor.fromFloat32Array([2.0, 0.1], [1, 2]);
    using v0 = Tensor.zeros([1, 2]);
    using w0 = Tensor.zeros([1, 2]);
    const lif = compute.lifStepEx(cur, v0, [0.9, 0.9], [1.0, 1.0], "soft");
    using lifS = lif.spikes;
    using lifVn = lif.vNext;
    using lifVp = lif.vPre;
    assert.deepEqual(Array.from(lifS.toFloat32Array()), [1, 0]);
    assert.equal(lifVn.numel, 2);
    assert.equal(lifVp.numel, 2);

    const aelif = compute.aelifStep(cur, v0, w0, "adapting");
    using aeS = aelif.spikes;
    using aeV = aelif.vNext;
    using aeW = aelif.wNext;
    using aeVp = aelif.vPre;
    assert.equal(aeS.numel, 2);
    assert.equal(aeV.numel, 2);
    assert.equal(aeW.numel, 2);
    assert.equal(aeVp.numel, 2);

    // Q4_0 quantized linear (inFeatures must be multiple of 32)
    const inF = 32;
    const outF = 2;
    using qx = Tensor.ones([1, inF]);
    const qw = Float32Array.from({ length: outF * inF }, (_, i) => (i < inF ? 1.0 : -1.0));
    using qy = compute.quantizedLinearQ4_0(qx, qw, outF, inF);
    assertClose(qy.toFloat32Array()[0]!, 32.0, 1.0);
    assertClose(qy.toFloat32Array()[1]!, -32.0, 1.0);

    // Losses & fused optimizers
    using pred = Tensor.fromFloat32Array([2.0, 4.0], [2]);
    using tgt = Tensor.fromFloat32Array([1.0, 2.0], [2]);
    const mse = compute.mseLossFwdBwd(pred, tgt);
    using mseGrad = mse.grad;
    assertClose(mse.loss, 2.5, 1e-5);
    assertClose(mseGrad.toFloat32Array()[0]!, 1.0, 1e-5);

    using param = Tensor.fromFloat32Array([1.0, 2.0], [2]);
    using grad = Tensor.fromFloat32Array([0.5, -0.5], [2]);
    using m = Tensor.zeros([2]);
    using v = Tensor.zeros([2]);
    compute.adamwStep(param, grad, m, v, 0.1, { step: 1 });
    assert.ok(param.toFloat32Array()[0]! < 1.0);

    assertClose(compute.parallelSumSquares([3, 4], 1), 25.0, 1e-5);
  });
});

describe("Layer 1.5: synop-dist", () => {
  it("creates 2D DeviceMesh, shards DTensor, runs DDP sync, FSDP all-gather, 1F1B & MagiSparse", () => {
    const mesh = dist.DeviceMesh.inProcess([2, 2], ["dp", "tp"]);
    assert.equal(mesh.worldSize, 4);
    assert.equal(mesh.ndim, 2);
    assert.deepEqual(mesh.coordOf(3), [1, 1]);
    assert.equal(mesh.globalRankAt([1, 0]), 2);
    assert.deepEqual(mesh.axisGroupRanks("tp"), [
      [0, 1],
      [2, 3],
    ]);

    using globalT = Tensor.fromFloat32Array([1, 2, 3, 4, 5, 6, 7, 8], [2, 4]);
    const shards = dist.distributeTensor(mesh, globalT, ["shard:0", "shard:1"]);
    assert.equal(shards.length, 4);
    assert.deepEqual(shards[0]!.shape, [1, 2]);
    for (const s of shards) s.dispose();

    // DDP gradient average across 2 ranks: (1 + 3)/2 = 2
    using g0 = Tensor.fromFloat32Array([1, 2], [2]);
    using g1 = Tensor.fromFloat32Array([3, 4], [2]);
    const synced = dist.ddpSyncGradients([g0, g1]);
    assert.deepEqual(Array.from(synced[0]!.toFloat32Array()), [2, 3]);
    assert.deepEqual(Array.from(synced[1]!.toFloat32Array()), [2, 3]);
    for (const s of synced) s.dispose();

    // FSDP shard + all-gather roundtrip
    const gathered = dist.fsdpShardAllGather(2, [4], [10, 20, 30, 40]);
    assert.equal(gathered.length, 2);
    assert.deepEqual(Array.from(gathered[0]!.toFloat32Array()), [10, 20, 30, 40]);
    for (const t of gathered) t.dispose();

    // 1F1B pipeline schedule
    const sched = dist.pipeline1f1bSchedule(4, 8, 0);
    assert.equal(sched.actions.length, 16);
    assert.ok(sched.peakInFlight <= 4);

    // MagiSparse context-parallel plan
    const plan = dist.MagiSparsePlan.plan([256, 512, 128, 384], 64, 4, {
      policy: "min_heap",
    });
    assert.equal(plan.cpSize, 4);
    assert.equal(plan.totalTokens, 1280);
    assert.ok(plan.flopImbalanceRatio() >= 1.0);
    const clip = plan.analyzeKvClip();
    assert.ok(clip.savedRatio >= 0 && clip.savedRatio <= 1);
    const hier = plan.analyzeHierarchicalKvExchange("two_stage", 2);
    assert.ok(hier.interNodeReductionFactor >= 1.0);

    const nccl = dist.ncclInfo();
    assert.equal(nccl.uniqueIdBytes, 128);
  });
});

describe("Layer 1/2: synop-graph", () => {
  it("builds SSA IrGraph, optimizes, plans memory, verifies alias safety, executes & AOT-roundtrips", () => {
    const gb = new graph.GraphBuilder();
    const x = gb.input([1, 4], "f32");
    using wT = Tensor.fromFloat32Array([1, 0, 0, 1, 0, 1, 1, 0], [2, 4]);
    const w = gb.param("w", wT);
    const mm = gb.matmul(x, w, true);
    const y = gb.activation(mm, "relu");
    gb.setOutputs([y]);
    const ir = gb.build();

    assert.ok(ir.numNodes >= 4);
    assert.ok(ir.verifyAliasHazardFree());
    const mp = ir.planMemory();
    assert.ok(mp.slotCount >= 1);
    const rep = ir.optimize();
    assert.ok(rep.optLiveOps <= rep.origLiveOps);

    // Execute via GraphExecutor
    const exec = graph.GraphExecutor.compile(ir, { optimize: true });
    exec.setInputF32(0, [2, -1, 3, 4]);
    exec.execute();
    const out = exec.readOutputF32(0);
    // row0: 2*1 + (-1)*0 + 3*0 + 4*1 = 6; row1: 2*0 + (-1)*1 + 3*1 + 4*0 = 2
    assertClose(out[0]!, 6.0, 1e-4);
    assertClose(out[1]!, 2.0, 1e-4);

    // AOT binary save/load roundtrip
    const aotBytes = ir.saveAotBytes();
    assert.ok(aotBytes.length > 0);
    const reloaded = graph.IrGraph.loadAotBytes(aotBytes);
    assert.equal(reloaded.numNodes, ir.numNodes);

    // LoopedGraphRunner fixed-point convergence: x <- 0.5 * x
    const lb = new graph.GraphBuilder();
    const s0 = lb.input([2], "f32");
    const s1 = lb.scale(s0, 0.5);
    lb.setOutputs([s1]);
    const loopIr = lb.build();
    const loopRes = graph.runLoop(loopIr, [8.0, -4.0], 30, 1e-4);
    assert.equal(loopRes.converged, true);
    assert.ok(Math.abs(loopRes.finalState[0]!) < 1e-3);

    // Backward graph, AVX2 codegen, SymEngine & metadata listings
    const code = graph.emitX8664Avx2AddKernel(256);
    assert.ok(code.length > 0);
    const [lo, hi] = graph.symBoundsDemo("seq_len", 16, 1024, 16);
    assert.equal(lo, 16);
    assert.equal(hi, 1024);
    assert.ok(graph.listCodegenTargets().length >= 8);
    assert.ok(graph.listAttentionMaskPredicates().length >= 5);
  });
});
