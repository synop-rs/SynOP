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

  it("executes FP8 E4M3/E5M2 scaled linear, fused residual-rmsnorm, fused silu-mul, GGUF (Q4_0/Q8_0/Q4_K/Q6_K), and Group-INT4 pack/linear", () => {
    // 1. FP8 E4M3 & E5M2 quantize + scaled linear (per-tensor & per-channel, with & without bias)
    const fp8Out = 4;
    const fp8In = 16;
    const wData = new Float32Array(fp8Out * fp8In);
    for (let r = 0; r < fp8Out; r++) {
      const rowScale = (r + 1) * 0.4;
      for (let c = 0; c < fp8In; c++) {
        wData[r * fp8In + c] = rowScale * Math.sin((r * 7 + c + 1) * 0.35);
      }
    }
    const xData = new Float32Array(2 * fp8In);
    for (let i = 0; i < xData.length; i++) {
      xData[i] = Math.cos((i + 1) * 0.27);
    }
    const biasData = new Float32Array([0.25, -0.5, 0.75, -0.1]);

    using wMat = Tensor.fromFloat32Array(wData, [fp8Out, fp8In]);
    using xMat = Tensor.fromFloat32Array(xData, [2, fp8In]);
    using bVec = Tensor.fromFloat32Array(biasData, [fp8Out]);
    using yRefNoBias = compute.matmul(xMat, wMat, true);
    const refNoBiasArr = yRefNoBias.toFloat32Array();
    const refWithBiasArr = Float32Array.from(
      refNoBiasArr,
      (v, idx) => v + biasData[idx % fp8Out]!,
    );

    const qE4Tensor = compute.quantizeFp8E4m3(wMat, false);
    using wFp8Pt = qE4Tensor.wFp8;
    using sFp8Pt = qE4Tensor.scale;
    assert.deepEqual(wFp8Pt.shape, [fp8Out, fp8In]);
    assert.deepEqual(sFp8Pt.shape, [1]);
    assert.equal(wFp8Pt.dtype, "float8_e4m3fn");
    using yE4Pt = compute.fp8ScaledLinear(xMat, wFp8Pt, sFp8Pt, false, bVec);
    assert.deepEqual(yE4Pt.shape, [2, fp8Out]);
    const yE4PtArr = yE4Pt.toFloat32Array();
    for (let i = 0; i < refWithBiasArr.length; i++) {
      assertClose(yE4PtArr[i]!, refWithBiasArr[i]!, 0.35, `fp8_e4m3_pt[${i}]`);
    }

    const qE4Chan = compute.quantizeFp8E4m3(wMat, true);
    using wFp8Pc = qE4Chan.wFp8;
    using sFp8Pc = qE4Chan.scale;
    assert.deepEqual(sFp8Pc.shape, [fp8Out]);
    using yE4Pc = compute.fp8ScaledLinear(xMat, wFp8Pc, sFp8Pc, false);
    const yE4PcArr = yE4Pc.toFloat32Array();
    for (let i = 0; i < refNoBiasArr.length; i++) {
      assertClose(yE4PcArr[i]!, refNoBiasArr[i]!, 0.25, `fp8_e4m3_pc[${i}]`);
    }

    const qE5Chan = compute.quantizeFp8E5m2(wMat, true);
    using wE5 = qE5Chan.wFp8;
    using sE5 = qE5Chan.scale;
    assert.equal(wE5.dtype, "float8_e5m2");
    using yE5 = compute.fp8ScaledLinear(xMat, wE5, sE5, true, bVec);
    const yE5Arr = yE5.toFloat32Array();
    for (let i = 0; i < refWithBiasArr.length; i++) {
      assertClose(yE5Arr[i]!, refWithBiasArr[i]!, 0.6, `fp8_e5m2_pc[${i}]`);
    }

    // 2. Fused Residual + RMSNorm
    using resIn = Tensor.fromFloat32Array([1.0, -2.0, 0.5, 1.5, -0.5, 2.5, 0.25, -1.25], [2, 4]);
    using deltaIn = Tensor.fromFloat32Array([0.5, 1.0, -0.25, 0.5, 1.5, -0.5, 0.75, 0.25], [2, 4]);
    using normW = Tensor.fromFloat32Array([1.2, 0.8, 1.5, 0.9], [4]);
    const fusedRn = compute.fusedResidualRmsnorm(resIn, deltaIn, normW, 1e-5);
    using outRes = fusedRn.residual;
    using outNormed = fusedRn.normed;
    using refSum = resIn.add(deltaIn);
    using refNorm = compute.rmsnorm(refSum, normW, 1e-5);
    const outResArr = outRes.toFloat32Array();
    const refSumArr = refSum.toFloat32Array();
    const outNormArr = outNormed.toFloat32Array();
    const refNormArr = refNorm.toFloat32Array();
    for (let i = 0; i < refSumArr.length; i++) {
      assertClose(outResArr[i]!, refSumArr[i]!, 1e-5, `fused_res[${i}]`);
      assertClose(outNormArr[i]!, refNormArr[i]!, 1e-5, `fused_norm[${i}]`);
    }

    // 3. Fused SiLU-Mul: silu(gate) * up
    const gateVals = [-2.0, -0.5, 0.0, 0.5, 1.5, 3.0];
    const upVals = [1.0, -2.0, 4.0, 0.5, -1.5, 2.0];
    using gateT = Tensor.fromFloat32Array(gateVals, [2, 3]);
    using upT = Tensor.fromFloat32Array(upVals, [2, 3]);
    using siluMulOut = compute.fusedSiluMul(gateT, upT);
    const siluMulArr = siluMulOut.toFloat32Array();
    for (let i = 0; i < gateVals.length; i++) {
      const g = gateVals[i]!;
      const expected = (g / (1.0 + Math.exp(-g))) * upVals[i]!;
      assertClose(siluMulArr[i]!, expected, 1e-5, `fused_silu_mul[${i}]`);
    }

    // 4. GGUF Packers (Q4_0, Q8_0, Q4_K, Q6_K) + Unified GGUF Linear
    const gOut = 4;
    const gIn = 256;
    const gwData = new Float32Array(gOut * gIn);
    for (let r = 0; r < gOut; r++) {
      for (let c = 0; c < gIn; c++) {
        gwData[r * gIn + c] = 0.25 * Math.sin((r * 13 + c + 1) * 0.09);
      }
    }
    const gxData = new Float32Array(2 * gIn);
    for (let i = 0; i < gxData.length; i++) {
      gxData[i] = 0.5 * Math.cos((i + 1) * 0.07);
    }
    using gwMat = Tensor.fromFloat32Array(gwData, [gOut, gIn]);
    using gxMat = Tensor.fromFloat32Array(gxData, [2, gIn]);
    using gBias = Tensor.fromFloat32Array([0.1, -0.2, 0.3, -0.4], [gOut]);
    using gRefBase = compute.matmul(gxMat, gwMat, true);
    const gRefWithBias = Float32Array.from(
      gRefBase.toFloat32Array(),
      (v, idx) => v + gBias.toFloat32Array()[idx % gOut]!,
    );

    using packedQ40 = compute.ggufPackQ40(gwMat);
    using packedQ80 = compute.ggufPackQ80(gwMat);
    using packedQ4K = compute.ggufPackQ4K(gwMat);
    using packedQ6K = compute.ggufPackQ6K(gwMat);
    assert.deepEqual(packedQ40.shape, [gOut, (gIn / 32) * 18]);
    assert.deepEqual(packedQ80.shape, [gOut, (gIn / 32) * 34]);
    assert.deepEqual(packedQ4K.shape, [gOut, (gIn / 256) * 144]);
    assert.deepEqual(packedQ6K.shape, [gOut, (gIn / 256) * 210]);
    assert.equal(packedQ4K.dtype, "uint8");
    assert.equal(packedQ80.dtype, "uint8");

    const ggufCases: Array<{
      scheme: compute.GgufQuantSchemeName;
      packed: Tensor;
      tol: number;
    }> = [
      { scheme: "q4_0", packed: packedQ40, tol: 0.5 },
      { scheme: "q8_0", packed: packedQ80, tol: 0.05 },
      { scheme: "q4_k", packed: packedQ4K, tol: 0.4 },
      { scheme: "q6_k", packed: packedQ6K, tol: 0.1 },
    ];
    for (const tc of ggufCases) {
      using gy = compute.ggufLinear(gxMat, tc.packed, gOut, gIn, tc.scheme, gBias);
      assert.deepEqual(gy.shape, [2, gOut]);
      const gyArr = gy.toFloat32Array();
      for (let i = 0; i < gRefWithBias.length; i++) {
        assertClose(gyArr[i]!, gRefWithBias[i]!, tc.tol, `gguf_${tc.scheme}[${i}]`);
      }
    }

    // 5. Group-INT4 Pack (asymmetric & symmetric) + Group-INT4 Linear
    const i4Out = 4;
    const i4In = 64;
    const groupSize = 32;
    const i4WData = new Float32Array(i4Out * i4In);
    for (let r = 0; r < i4Out; r++) {
      for (let c = 0; c < i4In; c++) {
        i4WData[r * i4In + c] = 0.5 * Math.sin((r * 11 + c + 1) * 0.17) + 0.1 * r;
      }
    }
    const i4XData = new Float32Array(2 * i4In);
    for (let i = 0; i < i4XData.length; i++) {
      i4XData[i] = 0.4 * Math.cos((i + 1) * 0.13);
    }
    using i4W = Tensor.fromFloat32Array(i4WData, [i4Out, i4In]);
    using i4X = Tensor.fromFloat32Array(i4XData, [2, i4In]);
    using i4Bias = Tensor.fromFloat32Array([0.2, -0.3, 0.4, -0.1], [i4Out]);
    using i4RefBase = compute.matmul(i4X, i4W, true);
    const i4RefWithBias = Float32Array.from(
      i4RefBase.toFloat32Array(),
      (v, idx) => v + i4Bias.toFloat32Array()[idx % i4Out]!,
    );

    const asym = compute.groupInt4Pack(i4W, groupSize, false);
    using asymQw = asym.qweight;
    using asymSc = asym.scales;
    assert.ok(asym.qzeros !== null);
    using asymQz = asym.qzeros;
    assert.deepEqual(asymQw.shape, [i4Out, i4In / 8]);
    assert.deepEqual(asymSc.shape, [i4Out, i4In / groupSize]);
    using asymY = compute.groupInt4Linear(i4X, asymQw, asymSc, groupSize, asymQz, i4Bias);
    assert.deepEqual(asymY.shape, [2, i4Out]);
    const asymArr = asymY.toFloat32Array();
    for (let i = 0; i < i4RefWithBias.length; i++) {
      assertClose(asymArr[i]!, i4RefWithBias[i]!, 0.35, `group_int4_asym[${i}]`);
    }

    const sym = compute.groupInt4Pack(i4W, groupSize, true);
    using symQw = sym.qweight;
    using symSc = sym.scales;
    assert.equal(sym.qzeros, null);
    using symY = compute.groupInt4Linear(i4X, symQw, symSc, groupSize, null, i4Bias);
    assert.deepEqual(symY.shape, [2, i4Out]);
    const symArr = symY.toFloat32Array();
    for (let i = 0; i < i4RefWithBias.length; i++) {
      assertClose(symArr[i]!, i4RefWithBias[i]!, 0.45, `group_int4_sym[${i}]`);
    }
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
