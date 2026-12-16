import assert from "node:assert/strict";
import { describe, it } from "node:test";

import * as synop from "../src/index.js";
import { Tensor } from "../src/tensor_core.js";

describe("Full 17-Crate Rust/Python Parity — Foundation & Layer 0–2", () => {
  it("runs dtype & opschema parity APIs and catalogs", () => {
    const c = synop.dtype.complexMulF64(1, 2, 3, 4);
    assert.ok(Math.abs(c.re - -5) < 1e-12 && Math.abs(c.im - 10) < 1e-12);

    const limits = synop.dtype.floatSpecLimits("f8_e4m3fn");
    assert.ok(limits.maxFiniteF32 > 400);
    assert.equal(synop.dtype.dtypeCategory("f32"), "StandardFloat");
    assert.equal(synop.dtype.customQuantExists(99999), false);

    const rng = new synop.dtype.PhiloxRng(123n);
    const forked = rng.fork(7n);
    assert.ok(forked.nextUnitF32() >= 0 && forked.nextUnitF32() <= 1);
    const shuf = rng.shuffleIndices(8);
    assert.equal(shuf.length, 8);

    const dtypeCat = synop.dtype.dtypeCodecCatalog();
    assert.ok(dtypeCat.complex128Bytes === 16 && dtypeCat.ggufQ40BlockBytes > 0);

    const firstOp = synop.opschema.listOps()[0]!;
    const details = synop.opschema.getOpDetails(firstOp.opcode);
    assert.equal(details.name, firstOp.name);
    const opCat = synop.opschema.opschemaSlotCatalog();
    assert.ok(opCat.coreOpTableLen >= 63);
  });

  it("runs hal, tensor, and io parity APIs and catalogs", () => {
    const pjrt = synop.hal.halPjrtBufferTypes();
    assert.ok(pjrt.f32 > 0 && pjrt.bf16 > 0);
    assert.equal(typeof synop.hal.cpuSupportsTensorCore("f32"), "boolean");
    const halCat = synop.hal.halAbiCatalog();
    assert.ok(halCat.pjrtBufferTypeF32 > 0 && halCat.simdVtableBytes > 0);

    const tensorCat = synop.tensor.tensorBackendCatalog();
    assert.equal(tensorCat.linalgBackendsRegistered, true);
    assert.equal(tensorCat.sparseSpatialBackendsRegistered, true);

    const ioCat = synop.io.ioFormatCatalog();
    assert.ok(ioCat.ggmlTypeQ40 > 0 && ioCat.ggufTensorInfoBytes > 0);
  });

  it("runs compute parity ops: broadcast, losses, backward kernels, RNG, and fused optimizers", () => {
    using a = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [2, 2]);
    using b = Tensor.fromFloat32Array(new Float32Array([10, 20]), [1, 2]);
    using added = synop.compute.binaryBroadcast(a, b, "add");
    assert.deepEqual(Array.from(added.toFloat32Array()), [11, 22, 13, 24]);

    using cmp = synop.compute.cmpBroadcast(a, b, "lt");
    assert.equal(cmp.numel, 4);

    using lse = synop.compute.logsumexpDim(a, 1, false);
    assert.deepEqual(lse.shape, [2]);

    using pred = Tensor.fromFloat32Array(new Float32Array([0.5, -0.5, 1.0, 0.0]), [2, 2]);
    using tgt = Tensor.fromFloat32Array(new Float32Array([1.0, 0.0, 0.0, 1.0]), [2, 2]);
    const l1 = synop.compute.l1LossFwdBwd(pred, tgt);
    assert.ok(Number.isFinite(l1.loss) && l1.loss > 0);
    assert.deepEqual(l1.grad.shape, [2, 2]);
    l1.grad.dispose();

    const bce = synop.compute.bceWithLogitsFwdBwd(pred, tgt);
    assert.ok(Number.isFinite(bce.loss) && bce.loss > 0);
    bce.grad.dispose();

    const smoothL1 = synop.compute.smoothL1LossFwdBwd(pred, tgt, { beta: 1.0 });
    assert.ok(Number.isFinite(smoothL1.loss));
    smoothL1.grad.dispose();

    using x = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [2, 2]);
    using dy = Tensor.fromFloat32Array(new Float32Array([1, 1, 1, 1]), [2, 2]);
    using dx = synop.compute.unaryMathBwd(dy, x, "exp");
    assert.deepEqual(dx.shape, [2, 2]);
    assert.ok(Math.abs(dx.toFloat32Array()[0]! - Math.exp(1)) < 1e-4);

    using p = Tensor.fromFloat32Array(new Float32Array([1.0, -1.0, 0.5, 2.0]), [4]);
    using g = Tensor.fromFloat32Array(new Float32Array([0.1, -0.2, 0.3, -0.1]), [4]);
    using m = Tensor.zeros([4]);
    using v = Tensor.zeros([4]);
    synop.compute.adamFusedStep(p, g, m, v, 0.01, { beta1: 0.9, beta2: 0.999, eps: 1e-8, step: 1 });
    assert.ok(Math.abs(p.toFloat32Array()[0]! - 1.0) > 1e-4);

    const cat = synop.compute.kernelCatalog();
    assert.ok(cat.flashAttnTiledCudaSrcBytes > 0);
  });

  it("runs dist parity APIs: Placement, DTensor, TP Linear/MLP, FSDP2, and catalog", () => {
    const mesh = synop.dist.initDeviceMesh([2], ["tp"]);
    const pShard = synop.dist.Placement.shard(0);
    const pRep = synop.dist.Placement.replicate();
    assert.equal(pShard.kind, "shard");
    assert.equal(pShard.shardDim, 0);
    assert.equal(pRep.kind, "replicate");

    using full = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]), [4, 2]);
    const dt = synop.dist.distributeDTensor(mesh, full, [pShard]);
    assert.deepEqual(dt.globalShape, [4, 2]);
    assert.equal(dt.localShards().length, 2);

    const wCol = new Float32Array(16).fill(0.25);
    const col = synop.dist.ColwiseParallelLinear.fromFullWeight(mesh, "tp", wCol, 4, 4);
    assert.equal(col.outFeaturesLocal, 2);

    const fsdpCfg = new synop.dist.FullyShardConfig({ prefetchDepth: 2, cpuOffload: false });
    const fsdpModel = new synop.dist.FullyShardedModel(mesh, fsdpCfg);
    assert.equal(fsdpModel.numUnits, 0);

    const distCat = synop.dist.distRuntimeCatalog();
    assert.ok(distCat.exportedSymbolCount >= 53);
  });

  it("runs graph parity APIs: GraphTracer, CSE/DCE/Fusion passes, SymEngine, TieredJitEngine, and catalog", () => {
    const tracer = new synop.graph.GraphTracer();
    const x = tracer.input([2, 4], "f32");
    const y = tracer.add(x, x);
    const z = tracer.relu(y);
    const g = tracer.finish([z]);
    assert.ok(g.numNodes >= 2);

    const cse = synop.graph.csePass(g);
    assert.ok(cse.graph.numNodes >= 2);
    const dce = synop.graph.dcePass(cse.graph);
    assert.ok(dce.graph.numNodes >= 2);
    const opt = synop.graph.optimizeGraphGeneral(dce.graph);
    assert.ok(opt.graph.numNodes >= 1);

    const memPlan = g.planMemoryHandle();
    const aliasDb = synop.graph.PointsToAliasDb.analyze(g, memPlan);
    assert.equal(aliasDb.verifyHazardFree(), true);

    const sym = new synop.graph.SymEngine();
    const nVar = sym.newVar("N", 16, 1024);
    sym.addGeConstraint(nVar.expr(), 16);
    const bounds = sym.boundsOf(nVar.expr());
    assert.equal(bounds.minVal, 16);
    assert.equal(sym.eval(nVar.expr(), [{ varId: nVar.id, value: 32 }]), 32);

    const guardCache = new synop.graph.SymbolicGuardCache();
    assert.equal(guardCache.isEmpty(), true);
    assert.equal(guardCache.len, 0);

    const jit = new synop.graph.TieredJitEngine(g);
    const outs = jit.runF32([new Float32Array([1, -2, 3, -4, 0.5, 0.5, -1, 2])]);
    assert.equal(outs[0]?.length, 8);
    assert.equal(jit.callCount, 1n);

    const gCat = synop.graph.graphCompilerCatalog();
    assert.ok(gCat.exportedSymbolCount >= 59);
  });
});

describe("Full 17-Crate Rust/Python Parity — Layer 3", () => {
  it("runs autograd parity APIs: Lbfgs, schedulers, JsFunction JVP/HVP/ForwardDualGuard, and catalog", () => {
    const stepLr = new synop.autograd.StepLR(0.1, 2, 0.5);
    assert.ok(Math.abs(stepLr.lrAt(0) - 0.1) < 1e-6);
    assert.ok(Math.abs(stepLr.lrAt(2) - 0.05) < 1e-6);

    const oneCycle = new synop.autograd.OneCycleLR(0.1, 10, { pctStart: 0.3, divFactor: 10, finalDivFactor: 100 });
    assert.ok(oneCycle.lrAt(3) > oneCycle.lrAt(0));

    using x0 = Tensor.fromFloat32Array(new Float32Array([3.0, -4.0]), [2]);
    using v0 = Tensor.fromFloat32Array(new Float32Array([1.0, 0.0]), [2]);
    const jvpRes = synop.autograd.jvp((d) => d.mul(d), x0, v0);
    assert.ok(Math.abs(jvpRes.primal.toFloat32Array()[0]! - 9.0) < 1e-4);
    assert.ok(Math.abs(jvpRes.tangent.toFloat32Array()[0]! - 6.0) < 1e-4);
    jvpRes.primal.dispose();
    jvpRes.tangent.dispose();

    using hess = Tensor.fromFloat32Array(new Float32Array([2, 0, 0, 4]), [2, 2]);
    using pt = Tensor.fromFloat32Array(new Float32Array([0, 0]), [2]);
    using vec = Tensor.fromFloat32Array(new Float32Array([1, 1]), [2]);
    using hvpQ = synop.autograd.hvpQuadratic(hess, pt, vec);
    const hvpArr = hvpQ.toFloat32Array();
    assert.ok(Math.abs(hvpArr[0]! - 2.0) < 1e-4 && Math.abs(hvpArr[1]! - 4.0) < 1e-4);

    assert.equal(synop.autograd.ForwardDualGuard.verifyNestedEnter(3), 3);

    const lbfgs = new synop.autograd.Lbfgs({ lr: 1.0, historySize: 5, maxLineSearch: 5 });
    const step = lbfgs.stepClosure([2.0, -3.0], (cur) => {
      const a = cur[0] ?? 0;
      const b = cur[1] ?? 0;
      return { loss: 0.5 * (a * a + b * b), grad: [a, b] };
    });
    assert.ok(step.loss < 6.5);

    const agCat = synop.autograd.autogradRuntimeCatalog();
    assert.ok(agCat.exportedSymbolCount >= 54);
  });

  it("runs nn parity APIs: spatial/norm/pool/RNN/LlamaConfig/TTT/DataLoader & catalog", () => {
    const bn2d = new synop.nn.BatchNorm2d(2, { eps: 1e-5, momentum: 0.1 });
    using img = Tensor.fromFloat32Array(new Float32Array(2 * 2 * 4 * 4).fill(1.5), [2, 2, 4, 4]);
    using bnOut = bn2d.forward(img);
    assert.deepEqual(bnOut.shape, [2, 2, 4, 4]);

    const pool = new synop.nn.MaxPool2d([2, 2], { stride: [2, 2], padding: [0, 0] });
    using pooled = pool.forward(img);
    assert.deepEqual(pooled.shape, [2, 2, 2, 2]);

    const ps = new synop.nn.PixelShuffle(2);
    using c4 = Tensor.fromFloat32Array(new Float32Array(1 * 4 * 2 * 2).fill(1.0), [1, 4, 2, 2]);
    using psOut = ps.forward(c4);
    assert.deepEqual(psOut.shape, [1, 1, 4, 4]);

    const gru = new synop.nn.GruCell(4, 6, 42n);
    assert.equal(gru.hiddenSize, 6);

    const llamaCfg = new synop.nn.LlamaConfig({
      vocabSize: 64,
      dModel: 16,
      nLayers: 1,
      nHeads: 2,
      nKvHeads: 2,
      dFf: 32,
      rmsEps: 1e-5,
      ropeTheta: 10000.0,
    });
    const llama = synop.nn.LlamaForCausalLM.fromConfig(llamaCfg, 7n);
    using logits = llama.forward([1, 2, 3], 1, 3);
    assert.deepEqual(logits.shape, [1, 3, 64]);

    const ttt = new synop.nn.TttLinearBlock(8, { baseLr: 0.05, seed: 11n });
    using seq = Tensor.fromFloat32Array(new Float32Array(4 * 8).fill(0.1), [4, 8]);
    const tttRes = ttt.forward(seq);
    assert.deepEqual(tttRes.output.shape, [4, 8]);
    tttRes.output.dispose();
    tttRes.adaptedWeight.dispose();
    tttRes.adaptedBias.dispose();

    const ds = new synop.nn.TensorDataset(
      new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]),
      new Float32Array([0, 1, 0, 1]),
      2,
      1,
    );
    const loader = new synop.nn.DataLoader(ds, 2, { sampler: "sequential" });
    assert.equal(loader.collectEpoch().length, 2);

    assert.equal(synop.nn.joinParamPath("layers.0", "weight"), "layers.0.weight");
    const nnCat = synop.nn.nnEnumCatalog();
    assert.ok(nnCat.exportedSymbolCount >= 188);
  });

  it("runs vision, audio, three_d, and inspect parity APIs", () => {
    using img = Tensor.fromFloat32Array(new Float32Array(1 * 4 * 4 * 4).fill(0.5), [1, 4, 4, 4]);
    const se = new synop.vision.SqueezeExcite2d(4, { rdRatio: 0.5, seed: 7n });
    using seOut = se.forward(img);
    assert.deepEqual(seOut.shape, [1, 4, 4, 4]);

    using small = Tensor.fromFloat32Array(new Float32Array([1, 2, 3, 4]), [1, 1, 2, 2]);
    using flipped = synop.vision.VisionTransforms.horizontalFlipNchw(small);
    assert.deepEqual(Array.from(flipped.toFloat32Array()), [2, 1, 4, 3]);
    const vCat = synop.vision.visionLayerCatalog();
    assert.ok(vCat.exportedSymbolCount >= 43);

    const logMel = synop.audio.LogMelFrontend.whisperDefault();
    const wave = new Float32Array(1600).map((_, i) => Math.sin(i * 0.05));
    using melSpec = logMel.extract(wave);
    assert.equal(melSpec.shape[1], 80);

    const muLaw = new synop.audio.MuLawCodec(256);
    const enc = muLaw.encode(new Float32Array([0.0, 0.5, -0.5]));
    const dec = muLaw.decode(enc);
    assert.equal(dec.length, 3);
    const aCat = synop.audio.audioRuntimeCatalog();
    assert.ok(aCat.exportedSymbolCount >= 42);

    const cam = synop.threeD.CameraIntrinsics.identity(8, 8, 8.0);
    const proj = synop.threeD.gaussian3dProjectSplats(
      new Float32Array([0, 0, 2]),
      new Float32Array([-2, -2, -2]),
      new Float32Array([1, 0, 0, 0]),
      new Float32Array([0.5, 0.5, 0.5]),
      new Float32Array([1.0]),
      cam,
    );
    assert.equal(proj.count, 1);

    const cfg3d = new synop.threeD.HashGridConfig({ numLevels: 4, tableSize: 1024, featDim: 2 });
    const nerf = new synop.threeD.InstantNgpNerfModel(cfg3d, { hiddenDim: 8, seed: 7n });
    using pts = Tensor.fromFloat32Array(new Float32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), [2, 3]);
    const q = nerf.queryPoints(pts);
    assert.equal(q.sigmas.length, 2);
    assert.equal(q.rgbs.length, 6);

    const tap = new synop.inspect.GradTap(101, { stage: "pre_sync" });
    assert.equal(tap.gradPathId, 101);
    const plugins = new synop.inspect.PluginRegistry();
    assert.ok(Array.isArray(plugins.summaries()));
    const iCat = synop.inspect.inspectRuntimeCatalog();
    assert.ok(iCat.exportedSymbolCount >= 53);
  });
});

describe("Full 17-Crate Rust/Python Parity — Layer 4–6", () => {
  it("runs model parity APIs: tokenizers, WeightKeyMapper, QatStePolicy, ModelGraphBuilder & catalog", () => {
    const mapper = new synop.model.WeightKeyMapper();
    mapper.addPrefix("model.layers.", "blocks.");
    assert.equal(mapper.mapHfToSynop("model.layers.0.attn"), "blocks.0.attn");

    const wp = new synop.model.WordPieceTokenizer({ "[UNK]": 0, hello: 1, world: 2 });
    assert.equal(wp.vocabSize, 3);
    const ids = wp.encode("hello world");
    assert.deepEqual(ids, [1, 2]);

    const qat = new synop.model.QatStePolicy({ dualAxis: true, stochasticBwdRounding: true });
    assert.equal(qat.isDualAxis, true);

    const gb = new synop.model.ModelGraphBuilder({ modelId: "demo_net", hiddenSize: 8 });
    gb.addLinearSubnet("backbone", 4, 8);
    const summary = gb.buildSummary();
    assert.equal(summary.modelId, "demo_net");

    const recipes = synop.model.listBuiltinRecipeSpecs();
    assert.ok(recipes.length >= 20);
    const mCat = synop.model.modelArchitectureCatalog();
    assert.ok(mCat.exportedSymbolCount >= 138);
  });

  it("runs serve parity APIs: DisaggConfig/Port, LogitProcessorChain, TelemetryRing, PipelineRegistry & catalog", () => {
    const dCfg = new synop.serve.DisaggConfig({ role: "prefill", localPeerId: 1 });
    const qDesc = synop.serve.KvBlockQuantDesc.denseF32(4, 2, 4, 1);
    const pool = new synop.serve.PagedKvPool(qDesc, 16);
    const kvMgr = new synop.serve.KvCacheManager(pool, qDesc);
    const sched = new synop.serve.ContinuousBatchScheduler({ maxQueueDepth: 16 });
    const backend = new synop.serve.InProcessKvTransferBackend(pool);
    const port = new synop.serve.DisaggregatedKvTransferPort(dCfg, kvMgr, sched, backend);
    assert.equal(port.role, "Prefill");
    const runs = synop.serve.DisaggregatedKvTransferPort.coalescePageRuns([1, 2, 3, 7, 8], [10, 11, 12, 20, 21], 4096n);
    assert.equal(runs.length, 2);

    const chain = new synop.serve.LogitProcessorChain();
    chain.addNoRepeatNgram(2);
    chain.addTypicalWarper({ mass: 0.9 });

    const ring = new synop.serve.BoundedTelemetryRing(64);
    assert.equal(ring.tryPush(1n, 120.5), true);
    assert.equal(ring.drainBatch(4).length, 1);

    const reg = new synop.serve.PipelineRegistry();
    assert.equal(reg.routeCount, 0);

    const sCat = synop.serve.serveEnumCatalog();
    assert.ok(sCat.kvQuantKinds.length >= 3);
  });

  it("runs framework parity APIs: StepSummary, TrainRunSummary & catalog", () => {
    const step = new synop.framework.StepSummary(1, 0.42, { gradNorm: 1.5 });
    assert.equal(step.step, 1);
    assert.ok(Math.abs(step.loss - 0.42) < 1e-5);

    const run = new synop.framework.TrainRunSummary(10, false, 0.15);
    assert.equal(run.totalSteps, 10);

    const fCat = synop.framework.frameworkRuntimeCatalog();
    assert.equal(fCat.exportedSymbolCount, 17);
  });

  it("enforces Step 1–3 Rust numeric & null safety across TS boundary", () => {
    assert.ok(synop.dtype.positiveF32(1e-5) > 0);
    assert.throws(() => synop.dtype.positiveF32(0));
    assert.throws(() => synop.dtype.positiveF32(Number.NaN));
    assert.equal(synop.dtype.unitIntervalF32(0.5), 0.5);
    assert.throws(() => synop.dtype.unitIntervalF32(1.5));
    assert.equal(synop.dtype.logProbF32(-0.5), -0.5);
    assert.throws(() => synop.dtype.logProbF32(0.1));
    assert.equal(synop.hal.isValidDeviceAddr(0n), false);
    assert.equal(synop.hal.isValidDeviceAddr(4096n), true);

    synop.compute.numericStatusClear();
    assert.equal(synop.compute.numericStatusSnapshot().isClean, true);

    using cmask = synop.compute.causalMaskF32(3);
    using probs = synop.compute.softmaxMaskSafe(cmask);
    synop.compute.assertFinite(probs);
    const pArr = probs.toFloat32Array();
    assert.ok(Math.abs(pArr[0]! - 1.0) < 1e-5 && pArr[1] === 0 && pArr[2] === 0);

    using gClean = Tensor.fromFloat32Array(new Float32Array([3.0, 4.0]), [2]);
    const clippedNorm = synop.autograd.clipAndVerifyGrads([gClean], 1.0);
    assert.ok(Math.abs(clippedNorm - 1.0) < 1e-5);

    using gNan = Tensor.fromFloat32Array(new Float32Array([1.0, Number.NaN]), [2]);
    assert.throws(() => synop.autograd.clipAndVerifyGrads([gNan], 1.0));
    assert.equal(synop.compute.numericStatusSnapshot().hasNan, true);
    synop.compute.numericStatusClear();
  });
});
