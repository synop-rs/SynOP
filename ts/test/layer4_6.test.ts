import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { Tensor, model, serve, framework, rl } from "../src/index.js";

function assertClose(actual: number, expected: number, tol = 1e-3, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg ?? "value"}: expected ${expected} ± ${tol}, got ${actual}`,
  );
}

describe("Layer 4: synop-model", () => {
  it("parses HfConfig, builds from 31-family ArchitectureRegistry, runs PrecisionMap, StateContainer, Banks & LoRA", () => {
    const reg = model.ArchitectureRegistry.withBuiltins();
    assert.ok(reg.recipeCount >= 31);
    assert.equal(reg.supportsModelType("llama"), true);
    assert.equal(reg.supportsModelType("deepseek_v3"), true);
    assert.equal(reg.supportsModelType("llada"), true);

    const cfgJson = JSON.stringify({
      model_type: "llama",
      architectures: ["LlamaForCausalLM"],
      vocab_size: 64,
      hidden_size: 16,
      intermediate_size: 32,
      num_hidden_layers: 1,
      num_attention_heads: 2,
      num_key_value_heads: 1,
    });
    const cfg = model.HfConfig.fromJsonStr(cfgJson);
    assert.equal(cfg.modelType, "llama");
    assert.equal(cfg.hiddenSize, 16);

    const built = reg.buildFromConfig(cfg, 42n);
    assert.ok(built.paramCount > 0);
    assert.ok(built.subnetCount >= 1);
    const card = built.card();
    assert.equal(card.vocabSize, 64);

    const wb = built.createWeightBank();
    assert.ok(wb.totalPhysicalBytes > 0n);
    const ab = built.createAdapterBank(wb, 8);
    assert.equal(ab.adapterCount, 0);
    const rt = built.createBoundRuntime(ab);
    assert.ok(rt.modelId.length > 0);

    // Precision SSOT & 14 presets
    assert.equal(model.allQuantRecipePresets().length, 14);
    const scope = model.precisionScopeFromDtype("bf16");
    assert.equal(scope.accumDtype, "float32");
    const pmgr = built.precisionManager("mixed_bf16");
    const pinfo = pmgr.resolvePath(0, "backbone");
    assert.equal(pinfo.accumDtype, "float32");

    // CoW ModelStateContainer
    const sc = built.stateContainer();
    using mem = Tensor.zeros([1, 8]);
    sc.insertSpiking("backbone", 1, mem);
    assert.equal(sc.slotCount, 1);
    const forked = sc.forkBranch(false);
    assert.equal(forked.slotCount, 1);
    assert.equal(sc.advanceEpoch(0n), 1n);

    // ModalityHash, GATE-07, ActionSafetyBounds, LoRA compose, PathGlobMatcher
    assert.equal(model.modalityRequiresFp32Coords("gaussian_splat_3d"), true);
    assert.equal(model.modalityRequiresFp32Coords("text"), false);
    const mh = model.modalityHash("vision", 1, [1, 3, 4, 4], "f32", Buffer.from([1, 2, 3, 4]));
    assert.equal(mh.length, 32);
    assert.equal(model.blake2b256(Buffer.from("synop")).length, 32);

    const bounds = new model.ActionSafetyBounds([-1, -1], [1, 1], 0.5);
    using rawAct = Tensor.fromFloat32Array([2.5, -3.0], [1, 2]);
    using clamped = bounds.clampActionChunk(rawAct);
    assertClose(clamped.toFloat32Array()[0]!, 1.0, 1e-5);
    assertClose(clamped.toFloat32Array()[1]!, -1.0, 1e-5);

    // LoRA W' = W + (alpha/r) * B @ A
    using baseW = Tensor.zeros([2, 2]);
    using loraA = Tensor.fromFloat32Array([1, 0], [1, 2]);
    using loraB = Tensor.fromFloat32Array([2, 3], [2, 1]);
    const lora = model.AdapterLayerWeights.lora(0, loraA, loraB, 1, 1.0);
    using merged = lora.apply(baseW);
    assert.deepEqual(Array.from(merged.toFloat32Array()), [2, 0, 3, 0]);

    const glob = new model.PathGlobMatcher("layers.*.self_attn.*");
    assert.equal(glob.matches("layers.0.self_attn.q_proj"), true);
    assert.equal(glob.matches("lm_head.weight"), false);
  });
});

describe("Layer 5: synop-serve", () => {
  it("runs StatelessTokenSampler, GrammarFSM, PagedKvPool/PrefixRadixCache, ContinuousBatchScheduler & Telemetry", () => {
    assert.ok(serve.monotonicNowNs() > 0n);

    // Batch-invariant Philox sampler & grammar mask
    const greedy = serve.SamplingParams.greedy(16);
    assert.equal(greedy.isGreedy, true);
    const sampler = new serve.StatelessTokenSampler(42n);
    const out = sampler.sampleStep([0.1, 0.2, 5.0, -1.0], greedy, {
      seqId: 1n,
      stepIndex: 0n,
      eosTokenIds: [0],
    });
    assert.equal(out.tokenId, 2);
    assert.equal(out.stopReason, "not_stopped");

    const fsm = serve.GrammarBitmaskFsm.fromAllowedTokens(4, [0, 3]);
    const masked = fsm.applyMask([1.0, 10.0, 20.0, 2.0]);
    assert.equal(masked.allowedCount, 2);
    assert.equal(masked.logits[1], Number.NEGATIVE_INFINITY);
    assert.equal(masked.logits[3], 2.0);

    // PagedKvPool + 4-tuple isolated PrefixRadixCache + KvCacheManager
    const qdesc = serve.KvBlockQuantDesc.denseF32(4, 2, 8, 2);
    assert.ok(qdesc.blockBytes > 0n);
    const pool = new serve.PagedKvPool(qdesc, 16);
    assert.equal(pool.freeBlocks, 16);

    const radix = new serve.PrefixRadixCache(pool, qdesc, 8);
    const prompt = [10, 20, 30, 40, 50, 60, 70, 80];
    const inserted = radix.insertPromptPages(prompt, { adapterSlotId: 1n });
    assert.equal(inserted, 2n);
    const hit = radix.matchPrefix(prompt, { adapterSlotId: 1n });
    assert.equal(hit.matchedPages, 2);
    assert.equal(hit.matchedTokens, 8);
    // Different adapterSlotId must be strictly isolated!
    const miss = radix.matchPrefix(prompt, { adapterSlotId: 2n });
    assert.equal(miss.matchedPages, 0);

    const kvMgr = new serve.KvCacheManager(pool, qdesc);
    kvMgr.allocateSequence(1n, 100n, 3);
    kvMgr.setSequenceTokenLen(100n, 12);
    const rew = kvMgr.rewindSequencePages(100n, 4);
    assert.equal(rew.committedTokenLen, 4);
    assert.ok(rew.reclaimedImmediatelyPages >= 1);
    kvMgr.freeSequence(100n);

    // ContinuousBatchScheduler, DecodeGraphBucketRunner, ByteVocabDetokenizer, Preemption, Telemetry
    const sched = new serve.ContinuousBatchScheduler();
    const ids = sched.submitRequest([1, 2, 3, 4], { maxNewTokens: 8 });
    assert.ok(ids.reqId > 0n && ids.seqId > 0n);
    const stepPlan = sched.planNextStep({ availableKvPages: 32 });
    assert.equal(stepPlan.isEmpty, false);
    assert.equal(stepPlan.prefillChunks, 1);

    const buckets = new serve.DecodeGraphBucketRunner([1, 2, 4, 8]);
    assert.equal(buckets.selectBucket(3), 4);
    buckets.markCaptured(4);

    const detok = new serve.ByteVocabDetokenizer([Buffer.from("hel"), Buffer.from("lo")]);
    assert.equal(detok.pushToken(0) + detok.pushToken(1) + detok.flush(), "hello");

    const gov = new serve.AdmissionGovernanceController();
    assert.ok(gov.checkAndReserve(1n, 2, 0.2, 0) > 0);
    gov.release(1n, 2, 16n);

    const hdr = new serve.LockFreeHdrHistogram();
    hdr.recordUs(100n);
    hdr.recordUs(200n);
    assert.equal(hdr.count, 2n);
    assert.ok(hdr.percentileUs(0.5) >= 100n);

    const sidecar = new serve.LiveTelemetrySidecar();
    sidecar.recordTtftUs(500n);
    sidecar.recordKvPages(4, 16);
    const slo = sidecar.snapshot();
    assertClose(slo.kvUtilizationRatio, 0.25, 1e-4);
  });
});

describe("Layer 6: synop-framework & synop::rl", () => {
  it("runs TrainConfig, GradAccumController, CheckpointStore & CallbackChain", () => {
    const cfg = new framework.TrainConfig({ maxSteps: 50, gradAccumSteps: 4, learningRate: 3e-4 });
    cfg.validate();
    assert.equal(cfg.maxSteps, 50);

    const ga = new framework.GradAccumController(2);
    assert.equal(ga.recordMicroStep(), false);
    assert.equal(ga.recordMicroStep(), true);
    assert.equal(ga.optimizerStep, 1);

    const clipped = framework.clipGradNormL2([3, 4], 2.5);
    assertClose(clipped.norm, 5.0, 1e-4);
    assertClose(clipped.grads[0]!, 1.5, 1e-4);

    const store = new framework.InMemoryCheckpointStore();
    store.save("step-10", 10, 1n, { w: [1, 2, 3] }, { loss: 0.25 });
    assert.deepEqual(store.listTags(), ["step-10"]);
    const loaded = store.load("step-10");
    assert.equal(loaded.step, 10);
    assert.deepEqual(Array.from(loaded.params[0]!.values), [1, 2, 3]);

    const hist = new framework.HistoryCallback();
    const chain = new framework.CallbackChain();
    chain.pushHistory(hist);
    assert.equal(chain.emitStepEnd(1, 0.5), "continue");
    assert.equal(hist.stepHistory().length, 1);
  });

  it("runs full universal RL suite (GRPO/RLOO/GAE/PPO/DPO/KTO/ORPO/OPD/DMD2/sCM/DDPO/Video/Audio/SAC/CQL/IQL/Dreamer & ReplayBuffers)", () => {
    const adv = rl.grpoAdvantages([0, 0, 1, 1], [1.0, 3.0, 2.0, 2.0]);
    assert.ok(adv[0]! < 0 && adv[1]! > 0);
    const rloo = rl.rlooAdvantages([0, 0, 0], [1.0, 2.0, 3.0]);
    assert.equal(rloo.length, 3);
    const gae = rl.gaeAdvantages([1, 1, 1], [0.5, 0.5, 0.5], [false, false, true]);
    assert.equal(gae.advantages.length, 3);

    const ppo = rl.ppoClipLoss([-1.0, -1.2], [-1.0, -1.0], [1.0, -0.5]);
    assert.ok(Number.isFinite(ppo.totalLoss));
    const dpo = rl.dpoLoss([-1.0], [-2.0], {
      refChosenLogp: [-1.2],
      refRejectedLogp: [-1.8],
      kind: "sigmoid",
    });
    assert.equal(dpo.accuracy, 1.0);
    const kto = rl.ktoLoss([-1.0, -2.0], [-1.2, -1.8], [true, false]);
    assert.ok(Number.isFinite(kto.loss));
    const orpo = rl.orpoLoss([-1.0], [-2.0]);
    assert.equal(orpo.accuracy, 1.0);
    const bt = rl.bradleyTerryRewardLoss([2.0], [1.0]);
    assert.equal(bt.accuracy, 1.0);

    // OPD & DMD2 & sCM & Video/Audio RL
    const opdEx = rl.opdDivergenceLossEx([-1.0, -0.5], [-0.8, -0.6], { kind: "jsd", beta: 0.5 });
    assert.ok(opdEx.loss >= 0);
    assert.equal(rl.opdHybridAdvantage([-1.0, -0.5], [-0.8, -0.6], 1.0).length, 2);

    const dmd = rl.dmdScoreMatchingGrad([0.5, -0.5], [0.4, -0.3], [0.1, -0.1]);
    assert.equal(dmd.grads.length, 2);
    assert.ok(rl.dmd2GanCriticLoss([1.0], [-1.0]) >= 0);
    assert.ok(Number.isFinite(rl.dmd2GanGeneratorLoss([0.5])));
    assert.ok(rl.scmConsistencyLoss([1.0, 2.0], [1.1, 1.9]).loss >= 0);

    const ddpo = rl.ddpoFlowGrpoLoss([-1.0, -1.1], [-1.0, -1.0], 0.5);
    assert.ok(Number.isFinite(ddpo.totalLoss));
    const vid = rl.videoTemporalConsistencyLoss([
      [1, 0],
      [1.1, 0.1],
      [1.2, 0.2],
    ]);
    assert.ok(vid >= 0);
    const rvq = rl.rvqMultiCodebookGrpoLoss([-1.0], [-1.0], [[-0.5]], [[-0.5]], 1.0, [0.5], 1.0);
    assert.ok(Number.isFinite(rvq.totalLoss));
    assert.equal(
      rl.audioTextAlignmentLoss([
        { textStart: 0, textEnd: 4, audioFrameStart: 0, audioFrameEnd: 12 },
      ]),
      0.0,
    );

    // Classic/Offline/World-Model RL & Replay Buffers
    assert.ok(rl.sacCriticLoss([1.0, 2.0], [1.5, 1.5]).loss > 0);
    assert.ok(Number.isFinite(rl.sacActorLoss([-1.0], [2.0], 0.2)));
    assert.ok(Number.isFinite(rl.td3ActorLoss([2.0, 3.0])));
    assert.ok(rl.doubleDqnHuberLoss([1.0], [2.0]).loss > 0);
    assert.ok(Number.isFinite(rl.cqlConservativePenalty([[1, 2]], [1.5])));
    assert.ok(rl.iqlExpectileLoss([2.0], [1.0], 0.7) > 0);
    assert.equal(rl.dreamerLambdaReturns([1, 1], [0.5, 0.5], [1, 0]).length, 2);
    assertClose(rl.symexp(rl.symlog(12.5)), 12.5, 1e-4);

    const urb = new rl.UniformReplayBuffer(16, 42n);
    urb.push([1, 2], [0.5], 1.0, [2, 3]);
    urb.push([2, 3], [-0.5], 0.5, [3, 4]);
    assert.equal(urb.length, 2);
    assert.equal(urb.sample(2).indices.length, 2);

    const prb = new rl.PrioritizedReplayBuffer(16, { alpha: 0.6, beta: 0.4, seed: 42n });
    prb.push([1, 2], [0.5], 1.0, [2, 3]);
    prb.push([2, 3], [-0.5], 0.5, [3, 4]);
    const pBatch = prb.sample(2);
    prb.updatePriorities(pBatch.indices, [0.5, 1.5]);
    assert.equal(pBatch.weights.length, 2);
  });
});
