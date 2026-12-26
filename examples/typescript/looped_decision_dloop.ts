/**
 * SynOP TypeScript / Node 20+ End-to-End Example (Pure C Node-API v9, TC39 `using` RAII).
 * Zero external runtime npm dependencies — uses pure built SynOP addon (`ts/dist`).
 *
 * For external npm consumers, replace `"../../ts/dist/src/index.js"` with `"@synop-rs/synop"`.
 *
 * Type-check:
 *   CUDA_VISIBLE_DEVICES= ./ts/node_modules/.bin/tsc --target ES2022 --module NodeNext \
 *     --moduleResolution NodeNext --lib ES2022,ESNext.Disposable --strict --noEmit \
 *     examples/typescript/looped_decision_dloop.ts
 */

import {
  Tensor,
  abiVersion,
  compute,
  coreOpCount,
  framework,
  nn,
  rl,
  serve,
  targetBackends,
  translate,
  version,
} from "../../ts/dist/src/index.js";

function fillWave(len: number, seed: number, bias = 0.0, scale = 0.5): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = Math.sin((i + 1) * 0.37 + seed) * scale + bias;
  }
  return out;
}

function main(): void {
  console.log(
    `=== SynOP TypeScript/Node 20 Quickstart (version=${version()}, abi=0x${abiVersion()
      .toString(16)
      .padStart(8, "0")}, coreOps=${coreOpCount()}, backends=[${targetBackends().join(",")}]) ===`,
  );

  // 1. Causal MaskSafe Softmax (TC39 `using` deterministic native handle release)
  using scores = Tensor.fromFloat32Array(
    new Float32Array([0.5, 1.2, -0.3, 0.1, 0.8, 0.4, -0.2, 0.3, 1.5]),
    [3, 3],
  );
  using causalMask = compute.causalMaskF32(3);
  using masked = scores.add(causalMask);
  using attn = compute.softmaxMaskSafe(masked);
  const attnArr = attn.toFloat32Array();
  console.log(
    `1. Causal SoftmaxMaskSafe [3x3]: row0=[${Array.from(attnArr.slice(0, 3))
      .map((v) => v.toFixed(4))
      .join(", ")}], row1=[${Array.from(attnArr.slice(3, 6))
      .map((v) => v.toFixed(4))
      .join(", ")}]`,
  );

  // 2. Layer 1 FP8 E4M3 Quantization + Scaled Linear
  const wArr = new Float32Array(2 * 32);
  for (let i = 0; i < wArr.length; i++) wArr[i] = ((i % 11) - 5) * 0.05;
  const xArr = new Float32Array(32);
  for (let i = 0; i < xArr.length; i++) xArr[i] = ((i % 7) - 3) * 0.1;
  using w = Tensor.fromFloat32Array(wArr, [2, 32]);
  using x = Tensor.fromFloat32Array(xArr, [1, 32]);
  const qFp8 = compute.quantizeFp8E4m3(w, true);
  using wFp8 = qFp8.wFp8;
  using wScale = qFp8.scale;
  using yFp8 = compute.fp8ScaledLinear(x, wFp8, wScale, false, null);
  const yArr = yFp8.toFloat32Array();
  console.log(
    `2. FP8 E4M3 ScaledLinear [1x32 -> 1x2]: [${yArr[0]!.toFixed(5)}, ${yArr[1]!.toFixed(5)}]`,
  );

  // 3. Householder Gated DeltaProduct (n_h=3) + AdaLN-RMSNorm + Adaptive-Delta
  const [batch, seqLen, nH, hK, hV, dK, dV] = [1, 3, 3, 2, 4, 4, 2];
  using qT = Tensor.fromFloat32Array(fillWave(batch * seqLen * hK * dK, 1.1), [batch, seqLen, hK, dK]);
  using kT = Tensor.fromFloat32Array(fillWave(batch * seqLen * nH * hK * dK, 2.3), [
    batch,
    seqLen,
    nH,
    hK,
    dK,
  ]);
  using vT = Tensor.fromFloat32Array(fillWave(batch * seqLen * nH * hV * dV, 3.7), [
    batch,
    seqLen,
    nH,
    hV,
    dV,
  ]);
  using aT = Tensor.fromFloat32Array(fillWave(batch * seqLen * hV, 4.9, -2.5, 0.25), [
    batch,
    seqLen,
    hV,
  ]);
  using bT = Tensor.fromFloat32Array(fillWave(batch * seqLen * nH * hV, 5.5, 1.0, 0.4), [
    batch,
    seqLen,
    nH,
    hV,
  ]);
  using aLogT = Tensor.fromFloat32Array([-2.0, -1.5, -2.2, -1.8], [hV]);
  using dtBiasT = Tensor.fromFloat32Array([-0.8, -1.0, -0.5, -1.2], [hV]);
  using initState = Tensor.zeros([batch, hV, dK, dV]);
  const gdpRes = compute.gatedDeltaProductRecurrence(
    qT,
    kT,
    vT,
    aT,
    bT,
    aLogT,
    dtBiasT,
    initState,
    true,
  );
  using gdpOut = gdpRes.out;
  using gdpState = gdpRes.state;
  const gdpArr = gdpOut.toFloat32Array();

  using hIn = Tensor.fromFloat32Array([0.8, -0.4, 1.2, 0.3, -0.6, 0.9, 0.2, -1.1], [2, 4]);
  using normW = Tensor.fromFloat32Array([1.0, 1.0, 1.0, 1.0], [4]);
  using scaleT = Tensor.fromFloat32Array([0.15, -0.1, 0.2, 0.05], [4]);
  using shiftT = Tensor.fromFloat32Array([0.02, -0.03, 0.01, 0.04], [4]);
  using normed = compute.adalnRmsnorm(hIn, normW, scaleT, shiftT, 1e-6);
  using gateLogits = Tensor.fromFloat32Array([0.6, -0.4], [2, 1]);
  using baseAlpha = Tensor.fromFloat32Array([0.2, 0.4, -0.1, 0.3], [4]);
  using loopState = compute.adaptiveDeltaStateUpdate(hIn, normed, gateLogits, baseAlpha);
  const loopArr = loopState.toFloat32Array();
  console.log(
    `3. GDP(n_h=3) out[0..2]=[${gdpArr[0]!.toFixed(4)}, ${gdpArr[1]!.toFixed(4)}] (state shape=[${gdpState.shape.join("x")}]) | AdaLN+AdaptiveDelta[0..4]=[${Array.from(
      loopArr.slice(0, 4),
    )
      .map((v) => v.toFixed(4))
      .join(", ")}]`,
  );

  // 4. NAVER DLoop Confidence + Recurrent LastLoop KV Slots
  const dloopProbs = [0.92, 0.85, 0.78];
  const confSum = nn.dloopStageConfidence(dloopProbs, "sum_log_prob");
  const confMean = nn.dloopStageConfidence(dloopProbs, "mean_log_prob");
  const confProd = nn.dloopStageConfidence(dloopProbs, "product_prob");
  const slotsPer = serve.recurrentKvEffectiveSlots("per_loop", 4);
  const slotsLast = serve.recurrentKvEffectiveSlots("last_loop", 4);
  console.log(
    `4. NAVER DLoop conf(sum=${confSum.toFixed(4)}, mean=${confMean.toFixed(4)}, prod=${confProd.toFixed(4)}) | KV slots per_loop=${slotsPer} -> last_loop=${slotsLast}`,
  );

  // 5. Calibrated Decision Scoring & System-2 Escalation Gate
  const scored = serve.scoreDecisionCandidates([0.3, 2.4, -0.5], 1.0);
  const gateFast = serve.evaluateEscalationGate(scored.probabilities, 0.75, 0.25, 0.6);
  const gateEsc = serve.evaluateEscalationGate([0.36, 0.34, 0.3], 0.75, 0.25, 0.6);
  console.log(
    `5. Calibrated Decision best=${scored.bestIndex} conf=${scored.confidence.toFixed(4)} | fastAccept=${gateFast.fastAccepted}, ambiguousFastAccept=${gateEsc.fastAccepted}`,
  );

  // 6. Layer 6 RLCD Proper Scoring Loss + Elastic Depth Distillation (Ladder k <- k+1)
  const rlcd = rl.calibratedDecisionLoss([0.6, 1.4, -0.3], 1, {
    rule: "hybrid",
    klCoef: 0.1,
    temperature: 1.0,
    refLogits: [0.2, 0.5, 0.1],
  });
  const reward = rl.rlcdReward(rlcd.probs, 1, "brier");
  const ladder = framework.depthLadderSchedule(4, "ladder");
  const dd = framework.depthDistillationStep([0.6, 1.1, -0.2, 0.1], [0.4, 1.5, -0.3, 0.0], {
    studentDepth: 1,
    teacherDepth: 2,
    maxLoops: 4,
    temperature: 1.25,
    mode: "ladder",
    divergence: "forward_kl",
    klWeight: 1.0,
    ceWeight: 0.25,
    anchorKlWeight: 0.05,
    anchorLogits: [0.2, 2.0, -0.4, -0.1],
    targetToken: 1,
  });
  console.log(
    `6. RLCD loss=${rlcd.totalLoss.toFixed(5)} (kl=${rlcd.klAnchor.toFixed(5)}, brierReward=${reward.toFixed(4)}) | DepthDistill(ladder=${JSON.stringify(ladder)}) totalLoss=${dd.totalLoss.toFixed(5)}, selfSpecAccept=${dd.selfSpecAcceptProb.toFixed(4)}`,
  );

  // 7. SynOP Central Hub Transpiler
  const rule = translate.translateSymbolThroughHub("pytorch", "F.silu", "jax_flax_linen");
  console.log(`7. Central Hub rewrite (pytorch F.silu -> jax_flax_linen): ${JSON.stringify(rule)}`);
}

main();
