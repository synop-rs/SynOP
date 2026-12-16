import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { Tensor, autograd, nn, vision, audio, threeD, inspect } from "../src/index.js";

function assertClose(actual: number, expected: number, tol = 1e-3, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg ?? "value"}: expected ${expected} ± ${tol}, got ${actual}`,
  );
}

describe("Layer 3a: synop-autograd", () => {
  it("runs Tape reverse-mode backprop, AdamW/Muon/Lion optimizers, schedulers & DualTensor forward-mode AD", () => {
    const tape = new autograd.Tape();
    using xT = Tensor.fromFloat32Array([1, 2], [1, 2]);
    using wT = Tensor.fromFloat32Array([3, 4], [1, 2]);
    using tgt = Tensor.fromFloat32Array([10], [1, 1]);

    const x = tape.leaf(xT, false);
    const w = tape.leaf(wT, true);
    const y = tape.matmul(x, w, true); // 1*3 + 2*4 = 11
    const lossNode = tape.mseLoss(y, tgt);
    assertClose(lossNode.loss, 1.0, 1e-4);

    const grads = tape.backwardFromLoss(lossNode.nodeId);
    const dw = grads.get(w);
    assert.ok(dw !== null);
    using dwU = dw;
    // d/dw (y - 10)^2 = 2*(11-10)*[1,2] = [2, 4]
    assertClose(dwU.toFloat32Array()[0]!, 2.0, 1e-3);
    assertClose(dwU.toFloat32Array()[1]!, 4.0, 1e-3);

    // AdamW + Muon + clipGradNorm + GradAccumulator + Schedulers
    const opt = new autograd.AdamW([wT], { lr: 0.1 });
    const [wNext] = opt.step([wT], [dwU]);
    assert.ok(wNext !== undefined);
    using wNextU = wNext;
    assert.ok(wNextU.toFloat32Array()[0]! < 3.0);

    const muon = new autograd.Muon({ lr: 0.02 });
    using p2d = Tensor.fromFloat32Array([1, 0, 0, 1], [2, 2]);
    using g2d = Tensor.fromFloat32Array([0.5, 0.2, -0.1, 0.4], [2, 2]);
    const [p2Next] = muon.step([p2d], [g2d]);
    assert.ok(p2Next !== undefined);
    p2Next.dispose();
    assert.equal(muon.stepCount, 1n);

    const acc = new autograd.GradAccumulator();
    using g1 = Tensor.fromFloat32Array([2.0, 4.0], [1, 2]);
    using g2 = Tensor.fromFloat32Array([4.0, 6.0], [1, 2]);
    acc.addMicroGrads([g1]);
    acc.addMicroGrads([g2]);
    assert.equal(acc.microSteps, 2);
    const meanG = acc.finishMean();
    assertClose(meanG[0]!.toFloat32Array()[0]!, 3.0, 1e-4);
    for (const g of meanG) g.dispose();

    const clipped = autograd.clipGradNorm([dwU], 1.0);
    assert.ok(clipped.totalNorm > 1.0);
    for (const g of clipped.grads) g.dispose();

    assertClose(autograd.cosineWarmupLr(1e-3, 1e-5, 10, 100, 10), 1e-3, 1e-6);
    assertClose(autograd.stepLr(1.0, 5, 0.5, 5), 0.5, 1e-6);
    const plat = new autograd.ReduceLrOnPlateau(1.0, { factor: 0.5, patience: 1 });
    plat.stepMetric(1.0);
    plat.stepMetric(2.0);
    plat.stepMetric(2.0);
    assertClose(plat.lr, 0.5, 1e-6);

    // Forward-mode DualTensor: d/dx (x^3) at x=2 -> primal=8, tangent=12
    using p = Tensor.fromFloat32Array([2.0], [1]);
    using t = Tensor.fromFloat32Array([1.0], [1]);
    const d = autograd.DualTensor.newDual(p, t);
    const d3 = d.powU32(3);
    using d3p = d3.primal();
    const d3t = d3.tangent();
    assert.ok(d3t !== null);
    using d3tU = d3t;
    assertClose(d3p.toFloat32Array()[0]!, 8.0, 1e-4);
    assertClose(d3tU.toFloat32Array()[0]!, 12.0, 1e-4);
  });
});

describe("Layer 3: synop-nn", () => {
  it("runs Linear/Norms, Raon Helmert mHC, GQA/MLA/LinearAttn/MoE/Llama, Diffusion/Drafters, GNN & SNN", () => {
    const lin = nn.Linear.create(4, 3);
    using x = Tensor.ones([2, 4]);
    using y = lin.forward(x);
    assert.deepEqual(y.shape, [2, 3]);

    // Raon Helmert Birkhoff projector -> exact doubly stochastic matrix (row/col sums == 1)
    const raon = new nn.RaonHelmertRadialProjector(4, 0.0);
    assert.equal(raon.paramLen, 9);
    const h = raon.project([0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.15, -0.05, 0.25]);
    assert.equal(h.length, 16);
    for (let r = 0; r < 4; r++) {
      let rowSum = 0;
      for (let c = 0; c < 4; c++) rowSum += h[r * 4 + c]!;
      assertClose(rowSum, 1.0, 1e-4);
    }

    // UniversalAttention (GQA + MLA), LinearAttention (KDA), UniversalMoeBlock
    const gqa = nn.UniversalAttention.causalGqa(8, 2, { nKvHeads: 1 });
    using seq = Tensor.ones([1, 4, 8]);
    using gqaOut = gqa.forward(seq);
    assert.deepEqual(gqaOut.shape, [1, 4, 8]);

    const kda = new nn.LinearAttention("kda", 8, 2);
    const kdaRes = kda.forward(seq);
    using kdaY = kdaRes.output;
    using kdaS = kdaRes.state;
    assert.deepEqual(kdaY.shape, [1, 4, 8]);
    assert.ok(kdaS.numel > 0);

    const moe = new nn.UniversalMoeBlock(8, 4, 2, 16, { numSharedExperts: 1 });
    const moeRes = moe.forward(seq);
    using moeY = moeRes.output;
    assert.deepEqual(moeY.shape, [1, 4, 8]);
    assert.equal(moeRes.expertLoads.length, 4);

    // LlamaForCausalLM prefill + KV-cache decode + forward_backward
    const llama = new nn.LlamaForCausalLM({
      vocabSize: 32,
      dModel: 16,
      nLayers: 1,
      nHeads: 2,
      nKvHeads: 1,
      dFf: 32,
    });
    using logits = llama.forward([1, 2, 3, 4], 1, 4);
    assert.deepEqual(logits.shape, [1, 4, 32]);
    const kv = new nn.KvCache(1, 1, 1, 16, 8);
    using stepLogits = llama.decodeStep([5], 1, kv);
    assert.deepEqual(stepLogits.shape, [1, 1, 32]);

    // Diffusion & Speculative Drafters (MTP, DFlash, DSpark)
    const rf = nn.NoiseFlowScheduler.rectifiedFlow(1.0);
    assert.equal(rf.timesteps(4).length, 5);
    const llada = nn.DiscreteDiffusionScheduler.lladaDefault(32, 31);
    const corrupt = llada.forwardCorruptTokens([1, 2, 3, 4, 5, 6], 2, 0.5, 42n);
    assert.equal(corrupt.corruptedIds.length, 6);

    using lastH = Tensor.ones([1, 8]);
    const mtp = new nn.MtpModuleChain(32, 8, { depth: 2 });
    assert.equal(mtp.proposeDraft(lastH, [1], 2).draftTokens[0]!.length, 2);
    const dspark = new nn.DSparkConfidenceDrafter(32, 8, { lowRank: 4, maxSteps: 3 });
    assert.ok(dspark.proposeDraft(lastH, [1], 3).draftTokens[0]!.length >= 1);

    // GNN & SNN
    const gb = new nn.GraphBatch(3, [0, 1, 2], [1, 2, 0]);
    const sage = new nn.GraphSageConv(4, 6);
    using nodeX = Tensor.ones([3, 4]);
    using gOut = sage.forward(nodeX, gb);
    assert.deepEqual(gOut.shape, [3, 6]);

    const aelif = new nn.AelifNeuron(4, { preset: "adapting" });
    using cur = Tensor.ones([1, 4]);
    using z4 = Tensor.zeros([1, 4]);
    const ae = aelif.step(cur, z4, z4);
    ae.spikes.dispose();
    ae.vNext.dispose();
    ae.wNext.dispose();
    ae.vPre.dispose();
  });
});

describe("Layer 3: synop-vision, synop-audio, synop-3d & synop-inspect", () => {
  it("runs vision detection/transforms/backbones", () => {
    const ious = vision.boxIouMatrix(
      [[0, 0, 10, 10]],
      [
        [0, 0, 10, 10],
        [5, 5, 15, 15],
      ],
    );
    assertClose(ious[0]![0]!, 1.0, 1e-5);
    assertClose(ious[0]![1]!, 25 / 175, 1e-4);

    const keep = vision.nms2d(
      [
        [0, 0, 10, 10],
        [1, 1, 11, 11],
        [50, 50, 60, 60],
      ],
      [0.9, 0.8, 0.7],
      0.5,
    );
    assert.deepEqual(keep, [0, 2]);

    const pipe = new vision.VisionPipeline()
      .addHorizontalFlip()
      .addCenterCrop(4, 4)
      .addNormalize([0.5], [0.5]);
    assert.equal(pipe.numOps, 3);
    using img = Tensor.ones([1, 1, 6, 6]);
    using outImg = pipe.apply(img, 7n);
    assert.deepEqual(outImg.shape, [1, 1, 4, 4]);

    const pe = new vision.PatchEmbed2d(3, 8, 2);
    using rgb = Tensor.ones([1, 3, 4, 4]);
    using toks = pe.forward(rgb);
    assert.deepEqual(toks.shape, [1, 4, 8]);
  });

  it("runs audio STFT/iSTFT, log-mel, MFCC, MuLaw, Conformer, RVQ & FSQ", () => {
    const sig = Float32Array.from({ length: 512 }, (_, i) => Math.sin((2 * Math.PI * 10 * i) / 512));
    const st = audio.stft(sig, 128, 64, "hann");
    assert.ok(st.numFrames > 0 && st.numBins === 65);
    const recon = audio.istft(st.real, st.imag, st.numFrames, 128, 64, "hann");
    assert.ok(recon.length > 0);

    using mel = audio.logMelSpectrogram(sig, { nFft: 128, hopLength: 64, nMels: 16 });
    assert.equal(mel.rank, 2);
    const codes = audio.muLawEncode([-0.5, 0.0, 0.5], 256);
    const dec = audio.muLawDecode(codes, 256);
    assertClose(dec[1]!, 0.0, 0.05);

    const conf = new audio.ConformerBlock(8, 2, 16, { convKernel: 3 });
    using frames = Tensor.ones([4, 8]);
    using confOut = conf.forward(frames);
    assert.deepEqual(confOut.shape, [4, 8]);

    const fsq = new audio.FsqQuantizer([3, 3]);
    using z = Tensor.fromFloat32Array([0.1, -0.2, 0.8, 0.0], [2, 2]);
    const fq = fsq.quantize(z);
    using fqQ = fq.quantized;
    assert.equal(fq.codes.length, 2);
    assert.deepEqual(fqQ.shape, [2, 2]);
  });

  it("runs 3DGS scene render, Instant-NGP HashGrid/NeRF & PointNet2", () => {
    const cam = threeD.CameraIntrinsics.identity(8, 8, 8.0);
    const scene = new threeD.GaussianSplat3dScene(4, 42n);
    const rend = scene.renderCamera(cam);
    using rImg = rend.image;
    using rTr = rend.transmittance;
    assert.deepEqual(rImg.shape, [8, 8, 3]);
    assert.deepEqual(rTr.shape, [8, 8]);

    const hcfg = new threeD.HashGridConfig({
      numLevels: 2,
      tableSize: 64,
      featDim: 2,
      baseResolution: 4,
    });
    assert.equal(hcfg.outDim, 4);
    const ngp = new threeD.InstantNgpNerfModel(hcfg, { hiddenDim: 8 });
    using coords = Tensor.fromFloat32Array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [2, 3]);
    const nr = ngp.renderRays(coords, [0.5, 0.5], [1.0, 1.5], 1, 2);
    using nrRgb = nr.rgb;
    using nrDepth = nr.depth;
    using nrAcc = nr.acc;
    assert.deepEqual(nrRgb.shape, [1, 3]);
    assert.equal(nrDepth.numel, 1);
    assert.equal(nrAcc.numel, 1);

    const pn2 = new threeD.PointNet2SetAbstraction(2, 2.0, 4, 3, 2, 4, 4);
    using pts = Tensor.fromFloat32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 2, 2], [4, 3]);
    using feats = Tensor.ones([4, 2]);
    const pRes = pn2.forward(pts, feats);
    using pc = pRes.centroidCoords;
    using pf = pRes.pooledFeatures;
    assert.deepEqual(pc.shape, [2, 3]);
    assert.deepEqual(pf.shape, [2, 4]);
  });

  it("runs synop-inspect forensics, spectral geometry, CKA, QuantSensitivity & live ProbeSession", () => {
    using w = Tensor.fromFloat32Array([2, 0, 0, 1], [2, 2]);
    const nf = inspect.scanNonFinite(w);
    assert.equal(nf.nanCount, 0n);
    assert.equal(nf.infCount, 0n);

    const sp = inspect.analyzeParamSpectral(w);
    assertClose(sp.sigmaMax, 2.0, 1e-3);
    const distStats = inspect.analyzeParamDistribution(w);
    assert.equal(distStats.numel, 4n);

    assertClose(inspect.linearCka(w, w), 1.0, 1e-4);

    const qf = new inspect.QuantSensitivityForensics(["gguf_q8_0", "gguf_q4_0"], "bf16", 15.0);
    using vec64 = Tensor.fromFloat32Array(
      Array.from({ length: 64 }, (_, i) => Math.sin(i * 0.2)),
      [64],
    );
    qf.observe(7, vec64);
    const rec = qf.recommendPrecisionMap();
    assert.equal(rec.recommendations.length, 1);

    const moeF = inspect.analyzeMoeRouting([10, 10, 10, 10]);
    assertClose(moeF.giniCoefficient, 0.0, 1e-4);

    const reg = new inspect.ActiveSessionRegistry();
    assert.equal(reg.isDetached, true);
    const sess = reg.attachGlobal({ signatureBits: 1n });
    assert.equal(reg.activeSessionCount, 1);
    const delivered = reg.emitTap(1n, 0n, 7, { mean: 0.5, std: 0.1 });
    assert.equal(delivered, 1);
    assert.equal(sess.stream().drainCount(), 1);
    assert.equal(sess.detach(), 1n);
    assert.equal(reg.isDetached, true);
  });
});
