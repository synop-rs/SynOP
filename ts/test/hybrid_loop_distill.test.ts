import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { Tensor, compute, framework, nn, rl, serve } from "../src/index.js";

function assertClose(actual: number, expected: number, tol = 1e-4, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg ?? "value"}: expected ${expected} ± ${tol}, got ${actual}`,
  );
}

function softplus(x: number): number {
  if (x > 20.0) return x;
  if (x < -20.0) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

function sigmoid(x: number): number {
  return 1.0 / (1.0 + Math.exp(-x));
}

function refGatedDeltaProductF64(
  q: Float32Array,
  k: Float32Array,
  v: Float32Array,
  a: Float32Array,
  b: Float32Array,
  aLog: Float32Array,
  dtBias: Float32Array,
  allowNegEigval: boolean,
  batch: number,
  seqLen: number,
  nH: number,
  hK: number,
  hV: number,
  dK: number,
  dV: number,
  state: Float64Array,
): Float64Array {
  const gva = Math.floor(hV / hK);
  const qScale = 1.0 / Math.sqrt(dK);
  const betaScale = allowNegEigval ? 2.0 : 1.0;
  const out = new Float64Array(batch * seqLen * hV * dV);

  for (let bi = 0; bi < batch; bi++) {
    for (let hv = 0; hv < hV; hv++) {
      const hk = Math.floor(hv / gva);
      const negExpA = -Math.exp(aLog[hv]!);
      const dtb = dtBias[hv]!;
      const stBase = (bi * hV + hv) * dK * dV;

      for (let t = 0; t < seqLen; t++) {
        const aVal = a[(bi * seqLen + t) * hV + hv]!;
        const g = negExpA * softplus(aVal + dtb);
        const decay = Math.exp(g);
        for (let idx = 0; idx < dK * dV; idx++) {
          state[stBase + idx] = state[stBase + idx]! * decay;
        }

        for (let j = 0; j < nH; j++) {
          const kBase = (((bi * seqLen + t) * nH + j) * hK + hk) * dK;
          let kNormSq = 0.0;
          for (let i = 0; i < dK; i++) {
            const ki = k[kBase + i]!;
            kNormSq += ki * ki;
          }
          const kInv = 1.0 / Math.sqrt(kNormSq + 1e-6);
          const kHat = new Float64Array(dK);
          for (let i = 0; i < dK; i++) {
            kHat[i] = k[kBase + i]! * kInv;
          }

          const bVal = b[((bi * seqLen + t) * nH + j) * hV + hv]!;
          const beta = sigmoid(bVal) * betaScale;
          const vBase = (((bi * seqLen + t) * nH + j) * hV + hv) * dV;

          const delta = new Float64Array(dV);
          for (let dv = 0; dv < dV; dv++) {
            let kvMem = 0.0;
            for (let dk = 0; dk < dK; dk++) {
              kvMem += state[stBase + dk * dV + dv]! * kHat[dk]!;
            }
            delta[dv] = (v[vBase + dv]! - kvMem) * beta;
          }

          for (let dk = 0; dk < dK; dk++) {
            const kh = kHat[dk]!;
            for (let dv = 0; dv < dV; dv++) {
              state[stBase + dk * dV + dv] = state[stBase + dk * dV + dv]! + kh * delta[dv]!;
            }
          }
        }

        const qBase = ((bi * seqLen + t) * hK + hk) * dK;
        let qNormSq = 0.0;
        for (let i = 0; i < dK; i++) {
          const qi = q[qBase + i]!;
          qNormSq += qi * qi;
        }
        const qInv = qScale / Math.sqrt(qNormSq + 1e-6);
        const oBase = ((bi * seqLen + t) * hV + hv) * dV;
        for (let dv = 0; dv < dV; dv++) {
          let acc = 0.0;
          for (let dk = 0; dk < dK; dk++) {
            acc += state[stBase + dk * dV + dv]! * (q[qBase + dk]! * qInv);
          }
          out[oBase + dv] = acc;
        }
      }
    }
  }
  return out;
}

describe("Householder Gated DeltaProduct (GDP), AdaLN RMSNorm & Adaptive-Delta Ops", () => {
  it("computes exact Gated DeltaProduct recurrence (n_h=3, GVA, allowNegEigval, prefill == decode)", () => {
    const batch = 2;
    const seqLen = 4;
    const nH = 3;
    const hK = 2;
    const hV = 4;
    const dK = 4;
    const dV = 3;

    const fillWave = (len: number, seed: number, bias = 0.0, scale = 0.5): Float32Array => {
      const arr = new Float32Array(len);
      for (let i = 0; i < len; i++) {
        arr[i] = Math.sin((i + 1) * 0.37 + seed) * scale + bias;
      }
      return arr;
    };

    const qArr = fillWave(batch * seqLen * hK * dK, 1.1);
    const kArr = fillWave(batch * seqLen * nH * hK * dK, 2.3);
    const vArr = fillWave(batch * seqLen * nH * hV * dV, 3.7);
    const aArr = fillWave(batch * seqLen * hV, 4.9, -2.5, 0.25);
    const bArr = fillWave(batch * seqLen * nH * hV, 5.5, 1.0, 0.4); // positive -> beta > 1 when neg eigval enabled
    const aLogArr = new Float32Array([-2.0, -1.5, -2.2, -1.8]);
    const dtBiasArr = new Float32Array([-0.8, -1.0, -0.5, -1.2]);

    using qT = Tensor.fromFloat32Array(qArr, [batch, seqLen, hK, dK]);
    using kT = Tensor.fromFloat32Array(kArr, [batch, seqLen, nH, hK, dK]);
    using vT = Tensor.fromFloat32Array(vArr, [batch, seqLen, nH, hV, dV]);
    using aT = Tensor.fromFloat32Array(aArr, [batch, seqLen, hV]);
    using bT = Tensor.fromFloat32Array(bArr, [batch, seqLen, nH, hV]);
    using aLogT = Tensor.fromFloat32Array(aLogArr, [hV]);
    using dtBiasT = Tensor.fromFloat32Array(dtBiasArr, [hV]);
    using initState = Tensor.zeros([batch, hV, dK, dV]);

    // 1. allowNegEigval = true cross-checked against independent f64 reference
    const resNeg = compute.gatedDeltaProductRecurrence(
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
    using outNeg = resNeg.out;
    using stateNeg = resNeg.state;
    assert.deepEqual(outNeg.shape, [batch, seqLen, hV, dV]);
    assert.deepEqual(stateNeg.shape, [batch, hV, dK, dV]);

    // Verify input state tensor was not mutated (detached CoW copy)
    const initCheck = initState.toFloat32Array();
    for (let i = 0; i < initCheck.length; i++) {
      assert.equal(initCheck[i], 0.0, `initState must stay untouched at index ${i}`);
    }

    const refState = new Float64Array(batch * hV * dK * dV);
    const refOut = refGatedDeltaProductF64(
      qArr,
      kArr,
      vArr,
      aArr,
      bArr,
      aLogArr,
      dtBiasArr,
      true,
      batch,
      seqLen,
      nH,
      hK,
      hV,
      dK,
      dV,
      refState,
    );
    const outNegArr = outNeg.toFloat32Array();
    const stateNegArr = stateNeg.toFloat32Array();
    for (let i = 0; i < refOut.length; i++) {
      assertClose(outNegArr[i]!, refOut[i]!, 1e-4, `gdp_neg_out[${i}]`);
    }
    for (let i = 0; i < refState.length; i++) {
      assertClose(stateNegArr[i]!, refState[i]!, 1e-4, `gdp_neg_state[${i}]`);
    }

    // 2. allowNegEigval = false (default) produces distinct outputs and matches reference
    const resPos = compute.gatedDeltaProductRecurrence(
      qT,
      kT,
      vT,
      aT,
      bT,
      aLogT,
      dtBiasT,
      initState,
    );
    using outPos = resPos.out;
    using statePos = resPos.state;
    const refPosState = new Float64Array(batch * hV * dK * dV);
    const refPosOut = refGatedDeltaProductF64(
      qArr,
      kArr,
      vArr,
      aArr,
      bArr,
      aLogArr,
      dtBiasArr,
      false,
      batch,
      seqLen,
      nH,
      hK,
      hV,
      dK,
      dV,
      refPosState,
    );
    const outPosArr = outPos.toFloat32Array();
    const statePosArr = statePos.toFloat32Array();
    let maxDiffBetweenModes = 0;
    for (let i = 0; i < refPosOut.length; i++) {
      assertClose(outPosArr[i]!, refPosOut[i]!, 1e-4, `gdp_pos_out[${i}]`);
      maxDiffBetweenModes = Math.max(maxDiffBetweenModes, Math.abs(outNegArr[i]! - outPosArr[i]!));
    }
    for (let i = 0; i < refPosState.length; i++) {
      assertClose(statePosArr[i]!, refPosState[i]!, 1e-4, `gdp_pos_state[${i}]`);
    }
    assert.ok(maxDiffBetweenModes > 1e-2, "allowNegEigval=true must differ from false");

    // 3. Step-by-step O(1) decode (S=1) reproduces prefill (S=4) exactly
    let curState = Tensor.zeros([batch, hV, dK, dV]);
    try {
      for (let t = 0; t < seqLen; t++) {
        const qStep = new Float32Array(batch * hK * dK);
        const kStep = new Float32Array(batch * nH * hK * dK);
        const vStep = new Float32Array(batch * nH * hV * dV);
        const aStep = new Float32Array(batch * hV);
        const bStep = new Float32Array(batch * nH * hV);

        for (let bi = 0; bi < batch; bi++) {
          qStep.set(
            qArr.subarray((bi * seqLen + t) * hK * dK, (bi * seqLen + t + 1) * hK * dK),
            bi * hK * dK,
          );
          kStep.set(
            kArr.subarray(
              (bi * seqLen + t) * nH * hK * dK,
              (bi * seqLen + t + 1) * nH * hK * dK,
            ),
            bi * nH * hK * dK,
          );
          vStep.set(
            vArr.subarray(
              (bi * seqLen + t) * nH * hV * dV,
              (bi * seqLen + t + 1) * nH * hV * dV,
            ),
            bi * nH * hV * dV,
          );
          aStep.set(
            aArr.subarray((bi * seqLen + t) * hV, (bi * seqLen + t + 1) * hV),
            bi * hV,
          );
          bStep.set(
            bArr.subarray((bi * seqLen + t) * nH * hV, (bi * seqLen + t + 1) * nH * hV),
            bi * nH * hV,
          );
        }

        using qStepT = Tensor.fromFloat32Array(qStep, [batch, 1, hK, dK]);
        using kStepT = Tensor.fromFloat32Array(kStep, [batch, 1, nH, hK, dK]);
        using vStepT = Tensor.fromFloat32Array(vStep, [batch, 1, nH, hV, dV]);
        using aStepT = Tensor.fromFloat32Array(aStep, [batch, 1, hV]);
        using bStepT = Tensor.fromFloat32Array(bStep, [batch, 1, nH, hV]);

        const stepRes = compute.gatedDeltaProductRecurrence(
          qStepT,
          kStepT,
          vStepT,
          aStepT,
          bStepT,
          aLogT,
          dtBiasT,
          curState,
          true,
        );
        using stepOut = stepRes.out;
        const stepOutArr = stepOut.toFloat32Array();
        for (let bi = 0; bi < batch; bi++) {
          for (let i = 0; i < hV * dV; i++) {
            const fullIdx = (bi * seqLen + t) * hV * dV + i;
            assertClose(stepOutArr[bi * hV * dV + i]!, outNegArr[fullIdx]!, 1e-5, `decode t=${t}`);
          }
        }
        curState.dispose();
        curState = stepRes.state;
      }

      const finalDecodeState = curState.toFloat32Array();
      for (let i = 0; i < stateNegArr.length; i++) {
        assertClose(finalDecodeState[i]!, stateNegArr[i]!, 1e-5, `decode final state[${i}]`);
      }
    } finally {
      curState.dispose();
    }

    // 4. Validation error on mismatched state shape
    using badState = Tensor.zeros([batch, hV, dK + 1, dV]);
    assert.throws(() =>
      compute.gatedDeltaProductRecurrence(qT, kT, vT, aT, bT, aLogT, dtBiasT, badState, true),
    );
  });

  it("computes AdaLN RMSNorm identity (scale=0, shift=0) and broadcast/per-row modulation", () => {
    const xVals = [1.0, -2.0, 0.5, 1.5, -0.5, 2.5, 0.25, -1.25];
    const wVals = [1.2, 0.8, 1.5, 0.9];
    using x = Tensor.fromFloat32Array(xVals, [2, 4]);
    using w = Tensor.fromFloat32Array(wVals, [4]);
    using zeroMod = Tensor.zeros([4]);

    // Identity: scale=0, shift=0 equals plain RMSNorm
    using adalnId = compute.adalnRmsnorm(x, w, zeroMod, zeroMod, 1e-5);
    using rmsRef = compute.rmsnorm(x, w, 1e-5);
    const idArr = adalnId.toFloat32Array();
    const rmsArr = rmsRef.toFloat32Array();
    assert.deepEqual(adalnId.shape, [2, 4]);
    for (let i = 0; i < rmsArr.length; i++) {
      assertClose(idArr[i]!, rmsArr[i]!, 1e-5, `adaln identity[${i}]`);
    }

    // Per-row [2, 4] scale + [4] broadcast shift
    const scaleRow = [0.2, -0.3, 0.5, 0.1, -0.1, 0.4, -0.25, 0.75];
    const shiftVec = [0.1, -0.2, 0.3, -0.4];
    using scaleT = Tensor.fromFloat32Array(scaleRow, [2, 4]);
    using shiftT = Tensor.fromFloat32Array(shiftVec, [4]);
    using adalnMod = compute.adalnRmsnorm(x, w, scaleT, shiftT, 1e-5);
    const modArr = adalnMod.toFloat32Array();
    for (let i = 0; i < rmsArr.length; i++) {
      const expected = rmsArr[i]! * (1.0 + scaleRow[i]!) + shiftVec[i % 4]!;
      assertClose(modArr[i]!, expected, 1e-5, `adaln mod[${i}]`);
    }

    // Invalid eps rejected cleanly
    assert.throws(() => compute.adalnRmsnorm(x, w, zeroMod, zeroMod, -1e-6));
    assert.throws(() => compute.adalnRmsnorm(x, w, zeroMod, zeroMod, Number.NaN));
    assert.throws(() => compute.adalnRmsnorm(x, w, zeroMod, zeroMod, Number.POSITIVE_INFINITY));
  });

  it("computes Adaptive-Delta gated state update for scalar and per-dim gates/alphas", () => {
    const stateVals = [1.0, -0.5, 2.0, 0.25, -1.5, 0.75, 0.0, 3.0];
    const propVals = [2.0, 0.5, 1.0, -0.75, 0.5, -0.25, 1.0, 1.0];
    using stateT = Tensor.fromFloat32Array(stateVals, [2, 4]);
    using propT = Tensor.fromFloat32Array(propVals, [2, 4]);

    // 1. Scalar gate [2, 1] + scalar baseAlphaRaw [1]
    const gateScalar = [0.4, -0.8];
    const alphaScalar = [0.5];
    using gateScT = Tensor.fromFloat32Array(gateScalar, [2, 1]);
    using alphaScT = Tensor.fromFloat32Array(alphaScalar, [1]);
    using outSc = compute.adaptiveDeltaStateUpdate(stateT, propT, gateScT, alphaScT);
    assert.deepEqual(outSc.shape, [2, 4]);
    const outScArr = outSc.toFloat32Array();
    for (let r = 0; r < 2; r++) {
      const g = sigmoid(gateScalar[r]!);
      const sp = softplus(alphaScalar[0]!);
      for (let c = 0; c < 4; c++) {
        const idx = r * 4 + c;
        const expected = stateVals[idx]! + g * sp * (propVals[idx]! - stateVals[idx]!);
        assertClose(outScArr[idx]!, expected, 1e-5, `adaptive_delta scalar[${idx}]`);
      }
    }

    // 2. Per-element gate [2, 4] + per-dim baseAlphaRaw [4] (including asymptotic branches)
    const gatePerElem = [0.0, 1.2, -1.5, 2.0, -0.5, 0.8, 3.0, -2.5];
    const alphaPerDim = [-25.0, 0.0, 1.5, 25.0];
    using gateVecT = Tensor.fromFloat32Array(gatePerElem, [2, 4]);
    using alphaVecT = Tensor.fromFloat32Array(alphaPerDim, [4]);
    using outVec = compute.adaptiveDeltaStateUpdate(stateT, propT, gateVecT, alphaVecT);
    const outVecArr = outVec.toFloat32Array();
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 4; c++) {
        const idx = r * 4 + c;
        const expected =
          stateVals[idx]! +
          sigmoid(gatePerElem[idx]!) * softplus(alphaPerDim[c]!) * (propVals[idx]! - stateVals[idx]!);
        assertClose(outVecArr[idx]!, expected, 1e-4, `adaptive_delta vec[${idx}]`);
      }
    }

    // 3. Identity when proposal == state
    using outId = compute.adaptiveDeltaStateUpdate(stateT, stateT, gateVecT, alphaVecT);
    const outIdArr = outId.toFloat32Array();
    for (let i = 0; i < stateVals.length; i++) {
      assertClose(outIdArr[i]!, stateVals[i]!, 1e-6, `adaptive_delta identity[${i}]`);
    }

    // 4. Shape mismatch validation
    using badAlpha = Tensor.fromFloat32Array([0.1, 0.2], [2]);
    assert.throws(() => compute.adaptiveDeltaStateUpdate(stateT, propT, gateScT, badAlpha));
  });
});

describe("NAVER DLoop Confidence Gating & RecurrentKvCacheMode", () => {
  it("evaluates all 3 DLoop stage confidence metrics and rejects invalid inputs", () => {
    const probs = [0.9, 0.8, 0.5];
    const expectedSum = Math.log(0.9) + Math.log(0.8) + Math.log(0.5);
    const expectedMean = expectedSum / 3.0;
    const expectedProd = 0.9 * 0.8 * 0.5;

    assertClose(nn.dloopStageConfidence(probs), expectedSum, 1e-5, "default sum_log_prob");
    assertClose(
      nn.dloopStageConfidence(probs, "sum_log_prob"),
      expectedSum,
      1e-5,
      "explicit sum_log_prob",
    );
    assertClose(
      nn.dloopStageConfidence(probs, "mean_log_prob"),
      expectedMean,
      1e-5,
      "mean_log_prob",
    );
    assertClose(
      nn.dloopStageConfidence(probs, "product_prob"),
      expectedProd,
      1e-5,
      "product_prob",
    );
    assertClose(
      nn.dloopStageConfidence(new Float32Array(probs), "product_prob"),
      expectedProd,
      1e-5,
      "Float32Array input",
    );

    // Zero probability clamping in log space and exact zero in product space
    const zLog = nn.dloopStageConfidence([0.0, 1.0], "sum_log_prob");
    assert.ok(Number.isFinite(zLog) && zLog < -10.0);
    assertClose(nn.dloopStageConfidence([0.0, 1.0], "product_prob"), 0.0, 1e-12);

    // Error cases
    assert.throws(() => nn.dloopStageConfidence([], "sum_log_prob"));
    assert.throws(() => nn.dloopStageConfidence([-0.1, 0.5], "product_prob"));
    assert.throws(() => nn.dloopStageConfidence([0.5, Number.NaN], "sum_log_prob"));
    assert.throws(() => nn.dloopStageConfidence([Number.POSITIVE_INFINITY], "mean_log_prob"));
    assert.throws(() => nn.dloopStageConfidence([Number.NEGATIVE_INFINITY], "product_prob"));
    assert.throws(() =>
      nn.dloopStageConfidence(probs, "unknown_metric" as nn.DLoopConfidenceMetricName),
    );
  });

  it("computes RecurrentKvCacheMode effective loop slots for per_loop and last_loop", () => {
    assert.equal(serve.recurrentKvEffectiveSlots("per_loop", 4), 4);
    assert.equal(serve.recurrentKvEffectiveSlots("per_loop", 1), 1);
    assert.equal(serve.recurrentKvEffectiveSlots("per_loop", 0), 1);
    assert.equal(serve.recurrentKvEffectiveSlots("last_loop", 8), 1);
    assert.equal(serve.recurrentKvEffectiveSlots("last_loop", 4), 1);
    assert.equal(serve.recurrentKvEffectiveSlots("last_loop", 1), 1);
    assert.equal(serve.recurrentKvEffectiveSlots("last_loop", 0), 1);
    assert.throws(() =>
      serve.recurrentKvEffectiveSlots("invalid_mode" as serve.RecurrentKvCacheModeName, 4),
    );
  });
});

describe("Elastic Depth Distillation Schedules & Analytical Gradients", () => {
  it("builds canonical ladder and top_teacher schedules and validates maxLoops", () => {
    assert.deepEqual(framework.depthLadderSchedule(4), [
      [1, 2],
      [2, 3],
      [3, 4],
    ]);
    assert.deepEqual(framework.depthLadderSchedule(4, "ladder"), [
      [1, 2],
      [2, 3],
      [3, 4],
    ]);
    assert.deepEqual(framework.depthLadderSchedule(4, "top_teacher"), [
      [1, 4],
      [2, 4],
      [3, 4],
    ]);
    assert.deepEqual(framework.depthLadderSchedule(2, "ladder"), [[1, 2]]);
    // Verify rl namespace re-export parity
    assert.deepEqual(rl.depthLadderSchedule(3, "top_teacher"), [
      [1, 3],
      [2, 3],
    ]);

    assert.throws(() => framework.depthLadderSchedule(1, "ladder"));
    assert.throws(() => framework.depthLadderSchedule(0, "top_teacher"));
    assert.throws(() =>
      framework.depthLadderSchedule(4, "bad_mode" as framework.DepthDistillationModeName),
    );
  });

  it("evaluates depthDistillationStep metrics and matches central finite-difference gradients across all 4 divergences", () => {
    const logits = [1.4, -0.3, 0.7, -0.9];
    const identical = framework.depthDistillationStep(logits, logits);
    assert.equal(identical.studentDepth, 1);
    assert.equal(identical.teacherDepth, 2);
    assertClose(identical.klLoss, 0.0, 1e-12, "identical klLoss");
    assertClose(identical.ceLoss, 0.0, 1e-12, "identical ceLoss");
    assertClose(identical.anchorKlLoss, 0.0, 1e-12, "identical anchorKlLoss");
    assertClose(identical.totalLoss, 0.0, 1e-12, "identical totalLoss");
    assert.equal(identical.teacherStudentTop1Match, true);
    assertClose(identical.selfSpecAcceptProb, 1.0, 1e-12, "identical accept prob");
    assert.equal(identical.dStudentLogits.length, logits.length);
    for (const g of identical.dStudentLogits) {
      assertClose(g, 0.0, 1e-12, "identical grad");
    }

    // Diverged student vs teacher with opposite argmax + anchor + ground-truth target
    const student = [0.6, 1.5, -0.4, 0.2];
    const teacher = [2.1, 0.3, -0.2, 0.4];
    const anchor = [0.2, 0.4, 0.1, -0.3];
    const divergences: Array<{
      name: framework.DepthDistillationDivergenceName;
      jsdBeta?: number;
      skewAlpha?: number;
    }> = [
      { name: "forward_kl" },
      { name: "reverse_kl" },
      { name: "jsd", jsdBeta: 0.4 },
      { name: "skew_kl", skewAlpha: 0.2 },
    ];

    for (const div of divergences) {
      const opts: framework.DepthDistillationOptions = {
        studentDepth: 2,
        teacherDepth: 4,
        maxLoops: 4,
        mode: "top_teacher",
        temperature: 1.5,
        divergence: div.name,
        klWeight: 0.8,
        ceWeight: 0.3,
        anchorKlWeight: 0.2,
        anchorLogits: anchor,
        targetToken: 0,
        ...(div.jsdBeta !== undefined ? { jsdBeta: div.jsdBeta } : {}),
        ...(div.skewAlpha !== undefined ? { skewAlpha: div.skewAlpha } : {}),
      };
      const res = framework.depthDistillationStep(student, teacher, opts);
      assert.equal(res.studentDepth, 2);
      assert.equal(res.teacherDepth, 4);
      assert.equal(res.teacherStudentTop1Match, false);
      assert.ok(res.klLoss > 0, `${div.name} klLoss > 0`);
      assert.ok(res.ceLoss > 0, `${div.name} ceLoss > 0`);
      assert.ok(res.anchorKlLoss > 0, `${div.name} anchorKlLoss > 0`);
      assert.ok(
        res.selfSpecAcceptProb >= 0.0 && res.selfSpecAcceptProb < 1.0,
        `${div.name} selfSpecAcceptProb in [0, 1)`,
      );
      assertClose(
        res.totalLoss,
        0.8 * res.klLoss + 0.3 * res.ceLoss + 0.2 * res.anchorKlLoss,
        1e-10,
        `${div.name} totalLoss decomposition`,
      );
      // Softmax shift invariance: sum of gradients == 0
      assertClose(
        res.dStudentLogits.reduce((acc, v) => acc + v, 0),
        0.0,
        1e-10,
        `${div.name} grad sum`,
      );

      // Central finite-difference verification of exact analytical dStudentLogits
      const eps = 1e-6;
      for (let i = 0; i < student.length; i++) {
        const plus = [...student];
        const minus = [...student];
        plus[i] = plus[i]! + eps;
        minus[i] = minus[i]! - eps;
        const lPlus = framework.depthDistillationStep(plus, teacher, opts).totalLoss;
        const lMinus = framework.depthDistillationStep(minus, teacher, opts).totalLoss;
        const fd = (lPlus - lMinus) / (2.0 * eps);
        assertClose(res.dStudentLogits[i]!, fd, 1e-5, `${div.name} dStudentLogits[${i}] vs FD`);
      }
    }

    // Verify rl namespace re-export parity
    const viaRl = rl.depthDistillationStep(student, teacher, {
      studentDepth: 1,
      teacherDepth: 2,
      maxLoops: 4,
    });
    assert.equal(viaRl.studentDepth, 1);
    assert.equal(viaRl.teacherDepth, 2);
    assert.ok(viaRl.klLoss > 0);

    // Validation errors
    assert.throws(() => framework.depthDistillationStep([], []));
    assert.throws(() => framework.depthDistillationStep([1.0, 2.0], [1.0]));
    assert.throws(() =>
      framework.depthDistillationStep(student, teacher, {
        studentDepth: 3,
        teacherDepth: 2,
        maxLoops: 4,
      }),
    );
    assert.throws(() =>
      framework.depthDistillationStep(student, teacher, { targetToken: 99 }),
    );
    assert.throws(() =>
      framework.depthDistillationStep(student, teacher, { temperature: 0.0 }),
    );
    assert.throws(() =>
      framework.depthDistillationStep([1.0, Number.NaN], [1.0, 2.0]),
    );
  });
});
