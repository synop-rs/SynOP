import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { Tensor, compute, framework, nn, rl } from "../src/index.js";

function assertClose(actual: number, expected: number, tol = 1e-4, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg ?? "value"}: expected ${expected} ± ${tol}, got ${actual}`,
  );
}

function pseudoF32(len: number, seed: number): Float32Array {
  let state = BigInt(seed) * 6364136223846793005n + 1n;
  const mask64 = (1n << 64n) - 1n;
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    state = (state * 6364136223846793005n + 1442695040888963407n) & mask64;
    const u = Number(state >> 33n) / 2147483648.0;
    out[i] = (u - 0.5) * 2.0;
  }
  return out;
}

function refDenseSdpaGqa(
  q: Float32Array,
  k: Float32Array,
  v: Float32Array,
  batch: number,
  hQ: number,
  hKv: number,
  n: number,
  d: number,
  causal: boolean,
): Float32Array {
  const gqa = Math.floor(hQ / hKv);
  const scale = 1.0 / Math.sqrt(d);
  const out = new Float32Array(batch * hQ * n * d);
  for (let bi = 0; bi < batch; bi++) {
    for (let hi = 0; hi < hQ; hi++) {
      const kvHi = Math.floor(hi / gqa);
      for (let qi = 0; qi < n; qi++) {
        const kEnd = causal ? qi + 1 : n;
        const qOff = ((bi * hQ + hi) * n + qi) * d;
        const scores = new Float64Array(kEnd);
        let mMax = Number.NEGATIVE_INFINITY;
        for (let ki = 0; ki < kEnd; ki++) {
          const kOff = ((bi * hKv + kvHi) * n + ki) * d;
          let dot = 0.0;
          for (let m = 0; m < d; m++) {
            dot += q[qOff + m]! * k[kOff + m]!;
          }
          const sc = dot * scale;
          if (sc > mMax) mMax = sc;
          scores[ki] = sc;
        }
        let lSum = 0.0;
        const acc = new Float64Array(d);
        for (let ki = 0; ki < kEnd; ki++) {
          const p = Math.exp(scores[ki]! - mMax);
          lSum += p;
          const vOff = ((bi * hKv + kvHi) * n + ki) * d;
          for (let m = 0; m < d; m++) {
            acc[m] = acc[m]! + p * v[vOff + m]!;
          }
        }
        const oOff = ((bi * hQ + hi) * n + qi) * d;
        for (let m = 0; m < d; m++) {
          out[oOff + m] = acc[m]! / lSum;
        }
      }
    }
  }
  return out;
}

describe("Multimodal Frontier Compute Primitives (Radial, SVG2, Sage, TDT, FAST DCT)", () => {
  it("radialSpatiotemporalAttn matches dense SDPA at single frame, enforces sparsity and temporal causality", () => {
    const b = 2;
    const hQ = 4;
    const hKv = 2;
    const sp = 12;
    const d = 16;
    const qArr = pseudoF32(b * hQ * sp * d, 101);
    const kArr = pseudoF32(b * hKv * sp * d, 102);
    const vArr = pseudoF32(b * hKv * sp * d, 103);

    using q = Tensor.fromFloat32Array(qArr, [b, hQ, sp, d]);
    using k = Tensor.fromFloat32Array(kArr, [b, hKv, sp, d]);
    using v = Tensor.fromFloat32Array(vArr, [b, hKv, sp, d]);

    const denseRes = compute.radialSpatiotemporalAttn(q, k, v, 1, sp, sp, false);
    using outDense = denseRes.out;
    assertClose(denseRes.activeDensity, 1.0, 1e-6, "single-frame dense density");
    assert.deepEqual(outDense.shape, [b, hQ, sp, d]);

    const refDense = refDenseSdpaGqa(qArr, kArr, vArr, b, hQ, hKv, sp, d, false);
    const gotDense = outDense.toFloat32Array();
    for (let i = 0; i < refDense.length; i++) {
      assertClose(gotDense[i]!, refDense[i]!, 1e-5, `radial dense[${i}]`);
    }

    // Multi-frame sparse decay & causal temporal isolation
    const frames = 8;
    const sp2 = 16;
    const d2 = 8;
    const n2 = frames * sp2;
    const q2Arr = pseudoF32(hQ * n2 * d2, 201);
    const k2Arr = pseudoF32(hKv * n2 * d2, 202);
    const v2Arr = pseudoF32(hKv * n2 * d2, 203);
    using q2 = Tensor.fromFloat32Array(q2Arr, [1, hQ, n2, d2]);
    using k2 = Tensor.fromFloat32Array(k2Arr, [1, hKv, n2, d2]);
    using v2 = Tensor.fromFloat32Array(v2Arr, [1, hKv, n2, d2]);

    const sparseRes = compute.radialSpatiotemporalAttn(q2, k2, v2, frames, sp2, 8, false);
    using outSparse = sparseRes.out;
    assert.ok(
      sparseRes.activeDensity > 0.0 && sparseRes.activeDensity < 0.6,
      `expected sparse density in (0, 0.6), got ${sparseRes.activeDensity}`,
    );
    const sparseArr = outSparse.toFloat32Array();
    assert.ok(sparseArr.every((x) => Number.isFinite(x)));

    const causalA = compute.radialSpatiotemporalAttn(q2, k2, v2, frames, sp2, 8, true);
    using outCausalA = causalA.out;
    assert.ok(causalA.activeDensity > 0.0 && causalA.activeDensity < sparseRes.activeDensity);

    // Perturb future frames t >= 1; frame t == 0 must remain identical under causalTemporal=true
    const v2PertArr = new Float32Array(v2Arr);
    for (let hi = 0; hi < hKv; hi++) {
      for (let t = 1; t < frames; t++) {
        for (let s = 0; s < sp2; s++) {
          const off = (hi * n2 + t * sp2 + s) * d2;
          for (let m = 0; m < d2; m++) {
            v2PertArr[off + m] = v2PertArr[off + m]! + 100.0;
          }
        }
      }
    }
    using v2Pert = Tensor.fromFloat32Array(v2PertArr, [1, hKv, n2, d2]);
    const causalB = compute.radialSpatiotemporalAttn(q2, k2, v2Pert, frames, sp2, 8, true);
    using outCausalB = causalB.out;
    const caArr = outCausalA.toFloat32Array();
    const cbArr = outCausalB.toFloat32Array();
    for (let hi = 0; hi < hQ; hi++) {
      for (let s = 0; s < sp2; s++) {
        const off = (hi * n2 + s) * d2;
        for (let m = 0; m < d2; m++) {
          assertClose(caArr[off + m]!, cbArr[off + m]!, 1e-6, `causal frame0 leakage`);
        }
      }
    }

    assert.throws(() => compute.radialSpatiotemporalAttn(q2, k2, v2, 0, sp2, 4, false));
    assert.throws(() => compute.radialSpatiotemporalAttn(q2, k2, v2, frames, sp2 + 1, 4, false));
  });

  it("svg2SemanticBlockSparseAttn matches dense SDPA at full clusters, sparsifies & stays deterministic", () => {
    const b = 2;
    const hQ = 4;
    const hKv = 2;
    const n = 32;
    const d = 16;
    const qArr = pseudoF32(b * hQ * n * d, 301);
    const kArr = pseudoF32(b * hKv * n * d, 302);
    const vArr = pseudoF32(b * hKv * n * d, 303);

    using q = Tensor.fromFloat32Array(qArr, [b, hQ, n, d]);
    using k = Tensor.fromFloat32Array(kArr, [b, hKv, n, d]);
    using v = Tensor.fromFloat32Array(vArr, [b, hKv, n, d]);

    for (const causal of [false, true]) {
      const fullRes = compute.svg2SemanticBlockSparseAttn(q, k, v, 8, 8, 4, causal);
      using outFull = fullRes.out;
      const got = outFull.toFloat32Array();
      const want = refDenseSdpaGqa(qArr, kArr, vArr, b, hQ, hKv, n, d, causal);
      for (let i = 0; i < want.length; i++) {
        assertClose(got[i]!, want[i]!, 1e-5, `svg2 full (causal=${causal})[${i}]`);
      }
      if (!causal) {
        assertClose(fullRes.activeDensity, 1.0, 1e-6, "svg2 non-causal full density");
      } else {
        assertClose(fullRes.activeDensity, (n + 1) / (2 * n), 1e-5, "svg2 causal full density");
      }
    }

    const sparseA = compute.svg2SemanticBlockSparseAttn(q, k, v, 8, 2, 4, false);
    const sparseB = compute.svg2SemanticBlockSparseAttn(q, k, v, 8, 2, 4, false);
    using outA = sparseA.out;
    using outB = sparseB.out;
    assert.ok(sparseA.activeDensity > 0.0 && sparseA.activeDensity < 0.5);
    assert.equal(sparseA.activeDensity, sparseB.activeDensity);
    assert.deepEqual(Array.from(outA.toFloat32Array()), Array.from(outB.toFloat32Array()));

    assert.throws(() => compute.svg2SemanticBlockSparseAttn(q, k, v, 0, 1, 4, false));
    assert.throws(() => compute.svg2SemanticBlockSparseAttn(q, k, v, 8, 9, 4, false));
  });

  it("sageSmoothQuantAttn preserves shift invariance under extreme +/-500 key outliers", () => {
    const b = 2;
    const hQ = 4;
    const hKv = 2;
    const n = 32;
    const d = 32;
    const qArr = pseudoF32(b * hQ * n * d, 401);
    const kCleanArr = pseudoF32(b * hKv * n * d, 402);
    const vArr = pseudoF32(b * hKv * n * d, 403);
    const kOutlierArr = new Float32Array(kCleanArr);
    for (let bi = 0; bi < b; bi++) {
      for (let hi = 0; hi < hKv; hi++) {
        for (let t = 0; t < n; t++) {
          const off = ((bi * hKv + hi) * n + t) * d;
          kOutlierArr[off] = kOutlierArr[off]! + 500.0;
          kOutlierArr[off + 3] = kOutlierArr[off + 3]! - 500.0;
          kOutlierArr[off + 7] = kOutlierArr[off + 7]! + 500.0;
        }
      }
    }

    using q = Tensor.fromFloat32Array(qArr, [b, hQ, n, d]);
    using kc = Tensor.fromFloat32Array(kCleanArr, [b, hKv, n, d]);
    using ko = Tensor.fromFloat32Array(kOutlierArr, [b, hKv, n, d]);
    using v = Tensor.fromFloat32Array(vArr, [b, hKv, n, d]);

    for (const causal of [false, true]) {
      using outClean = compute.sageSmoothQuantAttn(q, kc, v, 16, causal);
      using outOutlier = compute.sageSmoothQuantAttn(q, ko, v, 16, causal);
      const oc = outClean.toFloat32Array();
      const oo = outOutlier.toFloat32Array();
      const ref = refDenseSdpaGqa(qArr, kCleanArr, vArr, b, hQ, hKv, n, d, causal);

      let maxShiftDiff = 0.0;
      let mseOutlier = 0.0;
      for (let i = 0; i < oc.length; i++) {
        maxShiftDiff = Math.max(maxShiftDiff, Math.abs(oc[i]! - oo[i]!));
        const diff = oo[i]! - ref[i]!;
        mseOutlier += diff * diff;
      }
      mseOutlier /= oc.length;
      assert.ok(maxShiftDiff < 1e-2, `sage shift diff (causal=${causal})=${maxShiftDiff}`);
      assert.ok(mseOutlier < 2e-2, `sage MSE under outliers (causal=${causal})=${mseOutlier}`);
    }

    assert.throws(() => compute.sageSmoothQuantAttn(q, kc, v, 0, false));
  });

  it("tdtTransducerForwardLoss matches brute-force lattice sum and tdtGreedyDecode skips frames", () => {
    const durations = [0, 1, 2];
    const tokVals = new Float32Array([
      0.3, -0.4, -0.2, 0.7,
      0.5, -0.1, 0.8, -0.6,
    ]);
    const durVals = new Float32Array([
      -0.3, 0.4, 0.2, 0.1, -0.5, 0.6,
      0.2, 0.9, -0.4, -0.2, 0.3, 0.5,
    ]);
    using tokT = Tensor.fromFloat32Array(tokVals, [1, 2, 2, 2]);
    using durT = Tensor.fromFloat32Array(durVals, [1, 2, 2, 3]);

    const loss = compute.tdtTransducerForwardLoss(tokT, durT, [[1]], [2], durations, 0);
    assert.ok(Number.isFinite(loss) && loss >= 0.0);

    const softmax = (xs: Float32Array, off: number, len: number): number[] => {
      let m = Number.NEGATIVE_INFINITY;
      for (let i = 0; i < len; i++) m = Math.max(m, xs[off + i]!);
      const exps: number[] = [];
      let sum = 0.0;
      for (let i = 0; i < len; i++) {
        const e = Math.exp(xs[off + i]! - m);
        exps.push(e);
        sum += e;
      }
      return exps.map((e) => e / sum);
    };
    const pt = (ti: number, ui: number, sym: number): number =>
      softmax(tokVals, (ti * 2 + ui) * 2, 2)[sym]!;
    const pd = (ti: number, ui: number, di: number): number =>
      softmax(durVals, (ti * 2 + ui) * 3, 3)[di]!;

    const pBrute =
      pt(0, 0, 1) * pd(0, 0, 0) * pt(0, 1, 0) * pd(0, 1, 2) +
      pt(0, 0, 1) * pd(0, 0, 0) * pt(0, 1, 0) * pd(0, 1, 1) * pt(1, 1, 0) * pd(1, 1, 1) +
      pt(0, 0, 1) * pd(0, 0, 1) * pt(1, 1, 0) * pd(1, 1, 1) +
      pt(0, 0, 1) * pd(0, 0, 2) +
      pt(0, 0, 0) * pd(0, 0, 1) * pt(1, 0, 1) * pd(1, 0, 0) * pt(1, 1, 0) * pd(1, 1, 1) +
      pt(0, 0, 0) * pd(0, 0, 1) * pt(1, 0, 1) * pd(1, 0, 1);
    assertClose(Math.exp(-loss), pBrute, 1e-5, "TDT brute-force probability");

    // Validation rejections
    assert.throws(() => compute.tdtTransducerForwardLoss(tokT, durT, [[1]], [2], [], 0));
    assert.throws(() => compute.tdtTransducerForwardLoss(tokT, durT, [[0]], [2], durations, 0));
    assert.throws(() => compute.tdtTransducerForwardLoss(tokT, durT, [[1]], [2], durations, 2));

    // Greedy decode multi-frame skip test
    const gTok = new Float32Array([
      0.0, 5.0, 0.0, // t=0: emit 1, dur=3 -> skips frames 1,2
      0.0, 0.0, 5.0,
      0.0, 0.0, 5.0,
      5.0, 0.0, 0.0, // t=3: blank, dur=2 -> skips frame 4
      0.0, 5.0, 0.0,
      0.0, 0.0, 5.0, // t=5: emit 2, dur=1 -> done
    ]);
    const gDur = new Float32Array([
      0.0, 0.0, 0.0, 5.0,
      0.0, 5.0, 0.0, 0.0,
      0.0, 5.0, 0.0, 0.0,
      0.0, 0.0, 5.0, 0.0,
      0.0, 5.0, 0.0, 0.0,
      0.0, 5.0, 0.0, 0.0,
    ]);
    using gTokT = Tensor.fromFloat32Array(gTok, [6, 3]);
    using gDurT = Tensor.fromFloat32Array(gDur, [6, 4]);
    const decoded = compute.tdtGreedyDecode(gTokT, gDurT, [0, 1, 2, 3], 0, 4);
    assert.deepEqual(decoded.tokens, [1, 2]);
    assert.deepEqual(decoded.frameTimestamps, [0, 5]);
    assert.equal(decoded.framesSkipped, 3);

    assert.throws(() => compute.tdtGreedyDecode(gTokT, gDurT, [0, 1, 2, 3], 0, 0));
  });

  it("fastDctActionEncode and fastDctActionDecode achieve exact orthonormal & Parseval-bounded round-trip", () => {
    const b = 2;
    const h = 16;
    const a = 7;
    const actionsArr = new Float32Array(b * h * a);
    for (let bi = 0; bi < b; bi++) {
      for (let hi = 0; hi < h; hi++) {
        const phase = (hi / h) * (2.0 * Math.PI);
        for (let ai = 0; ai < a; ai++) {
          const freq = 1.0 + 0.25 * ai;
          const offset = bi * 0.7 + ai * 0.15;
          actionsArr[(bi * h + hi) * a + ai] =
            Math.sin(phase * freq + offset) + 0.3 * Math.cos(phase * 0.5 + offset);
        }
      }
    }
    using actions = Tensor.fromFloat32Array(actionsArr, [b, h, a]);
    const scale = 100.0;

    const encoded = compute.fastDctActionEncode(actions, scale);
    using tokens = encoded.tokens;
    using coeffs = encoded.coeffs;
    assert.equal(tokens.dtype, "int32");
    assert.equal(coeffs.dtype, "float32");
    assert.deepEqual(tokens.shape, [b, h, a]);
    assert.deepEqual(coeffs.shape, [b, h, a]);

    // Exact unquantized round-trip via F32 coeffs (scale = 1.0)
    using reconExact = compute.fastDctActionDecode(coeffs, 1.0);
    const exactArr = reconExact.toFloat32Array();
    let maxExactErr = 0.0;
    for (let i = 0; i < actionsArr.length; i++) {
      maxExactErr = Math.max(maxExactErr, Math.abs(exactArr[i]! - actionsArr[i]!));
    }
    assert.ok(maxExactErr < 1e-5, `orthonormal IDCT(DCT(x)) max err=${maxExactErr}`);

    // Quantized I32 round-trip within Parseval RMS bound < 0.5 / scale
    using reconQuant = compute.fastDctActionDecode(tokens, scale);
    const quantArr = reconQuant.toFloat32Array();
    let mse = 0.0;
    for (let i = 0; i < actionsArr.length; i++) {
      const err = quantArr[i]! - actionsArr[i]!;
      mse += err * err;
    }
    const rmsErr = Math.sqrt(mse / actionsArr.length);
    assert.ok(rmsErr < 0.5 / scale, `quantized RMS err=${rmsErr} >= ${0.5 / scale}`);

    assert.throws(() => compute.fastDctActionEncode(actions, 0.0));
    assert.throws(() => compute.fastDctActionEncode(actions, -5.0));
    assert.throws(() => compute.fastDctActionEncode(actions, Number.NaN));
    assert.throws(() => compute.fastDctActionDecode(tokens, 0.0));
  });
});

describe("Looped Diffusion & Real-Time Chunking (RTC) Primitives", () => {
  it("rtcBlendPrefixInpaint preserves committed prefix bit-exactly, decays smoothly, and copies suffix", () => {
    const horizon = 10;
    const actionDim = 3;
    const prev = new Float32Array(horizon * actionDim);
    const prop = new Float32Array(horizon * actionDim);
    for (let t = 0; t < horizon; t++) {
      for (let a = 0; a < actionDim; a++) {
        prev[t * actionDim + a] = 1.0 + 0.1 * a;
        prop[t * actionDim + a] = 5.0 + 0.2 * a;
      }
    }

    const committed = 3;
    const delay = 4;
    const stitched = nn.rtcBlendPrefixInpaint(prev, prop, horizon, actionDim, committed, delay, 3.0);
    assert.equal(stitched.length, horizon * actionDim);

    // 1. Committed prefix 0..3 is bit-exact copy of prev
    for (let t = 0; t < committed; t++) {
      for (let a = 0; a < actionDim; a++) {
        assert.equal(stitched[t * actionDim + a], prev[t * actionDim + a]);
      }
    }

    // 2. Transition window 3..7 transitions monotonically from prev toward prop
    let lastVal = prev[0]!;
    for (let t = committed; t < committed + delay; t++) {
      const val = stitched[t * actionDim]!;
      assert.ok(val > lastVal && val < prop[0]!, `non-monotone blend at t=${t}: ${val}`);
      lastVal = val;
    }

    // 3. Fresh suffix 7..10 is bit-exact copy of prop
    for (let t = committed + delay; t < horizon; t++) {
      for (let a = 0; a < actionDim; a++) {
        assert.equal(stitched[t * actionDim + a], prop[t * actionDim + a]);
      }
    }

    // Validation errors
    assert.throws(() => nn.rtcBlendPrefixInpaint(prev, prop, horizon, actionDim, horizon + 1, 2, 3.0));
    assert.throws(() => nn.rtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2, 2, 0.0));
    assert.throws(() => nn.rtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2, 2, Number.NaN));
  });

  it("latentCycleShiftFrames performs exact cyclic frame shift and bit-identical round-trip inverse", () => {
    const b = 2;
    const f = 8;
    const s = 3;
    const d = 4;
    const data = new Float32Array(b * f * s * d);
    for (let i = 0; i < data.length; i++) {
      data[i] = i * 0.37 - 11.25;
    }
    using x = Tensor.fromFloat32Array(data, [b, f, s, d]);

    for (const shift of [0, 1, 3, 7, 8, 19]) {
      using shifted = nn.latentCycleShiftFrames(x, shift);
      assert.deepEqual(shifted.shape, [b, f, s, d]);
      const shiftedArr = shifted.toFloat32Array();
      for (let bi = 0; bi < b; bi++) {
        for (let fi = 0; fi < f; fi++) {
          const srcF = (fi + shift) % f;
          for (let si = 0; si < s; si++) {
            for (let di = 0; di < d; di++) {
              const dstIdx = ((bi * f + fi) * s + si) * d + di;
              const srcIdx = ((bi * f + srcF) * s + si) * d + di;
              assert.equal(shiftedArr[dstIdx], data[srcIdx], `shift=${shift} mismatch`);
            }
          }
        }
      }

      using restored = nn.latentCycleShiftFrames(shifted, shift, true);
      const restoredArr = restored.toFloat32Array();
      for (let i = 0; i < data.length; i++) {
        assert.equal(restoredArr[i], data[i], `round-trip shift=${shift} mismatch at ${i}`);
      }
    }

    // Non-4D tensor rejected
    using bad3d = Tensor.zeros([2, 4, 4]);
    assert.throws(() => nn.latentCycleShiftFrames(bad3d, 1));
  });
});

describe("Multimodal & Physical AI Training Primitives (MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL)", () => {
  it("meanFlowStep computes exact targets, adaptive weights, JVP clipping, and FD-verified gradients", () => {
    const uPred = [0.6, -0.4, 1.1, 0.2];
    const vT = [0.9, -0.2, 0.7, 0.5];
    const jvp = [0.4, -0.8, 0.2, -0.6];
    const r = 0.2;
    const t = 0.8;

    for (const adaptiveP of [0.0, 0.5, 1.0]) {
      const opts = { adaptiveP, adaptiveC: 0.05 };
      const res = framework.meanFlowStep(uPred, vT, jvp, r, t, opts);
      assertClose(res.r, r, 1e-12);
      assertClose(res.t, t, 1e-12);
      assertClose(res.intervalSpan, t - r, 1e-12);
      assert.equal(res.uTarget.length, uPred.length);
      for (let i = 0; i < uPred.length; i++) {
        assertClose(res.uTarget[i]!, vT[i]! - (t - r) * jvp[i]!, 1e-12, `uTarget[${i}]`);
      }

      // Central finite-difference check of dUPred against effectivePotentialLoss
      const eps = 1e-6;
      for (let i = 0; i < uPred.length; i++) {
        const plus = [...uPred];
        const minus = [...uPred];
        plus[i] = plus[i]! + eps;
        minus[i] = minus[i]! - eps;
        const pPlus = framework.meanFlowStep(plus, vT, jvp, r, t, opts).effectivePotentialLoss;
        const pMinus = framework.meanFlowStep(minus, vT, jvp, r, t, opts).effectivePotentialLoss;
        const fd = (pPlus - pMinus) / (2.0 * eps);
        assertClose(res.dUPred[i]!, fd, 1e-6, `meanFlow p=${adaptiveP} dUPred[${i}]`);
      }
    }

    // JVP norm clipping + rl namespace re-export parity
    const clipped = rl.meanFlowStep(uPred, vT, [10.0, 0.0, 0.0, 0.0], 0.0, 1.0, {
      jvpClipNorm: 1.0,
    });
    assertClose(clipped.uTarget[0]!, vT[0]! - 1.0, 1e-12, "jvpClipNorm");

    // Validation rejections
    assert.throws(() => framework.meanFlowStep(uPred, vT, jvp, 0.8, 0.2));
    assert.throws(() => framework.meanFlowStep([], [], [], 0.0, 1.0));
    assert.throws(() => framework.meanFlowStep(uPred, vT, jvp, 0.2, 0.8, { adaptiveC: 0.0 }));
  });

  it("shortcutScfmStep computes SC + FM anchor + cumulative losses and FD-verified dS2d & dSBase", () => {
    const s2d = [0.7, -0.3, 0.5, 1.2];
    const s1 = [0.4, -0.5, 0.2, 0.8];
    const s2 = [0.8, -0.1, 0.6, 1.0];
    const sBase = [0.3, 0.9, -0.4, 0.2];
    const vTrue = [0.5, 0.6, -0.2, 0.4];
    const sCum = [0.65, -0.25, 0.45, 0.95];
    const t = 0.25;
    const d = 0.125;
    const opts = {
      sBase,
      vTrue,
      cumulativeTarget: sCum,
      scWeight: 1.0,
      fmWeight: 0.3,
      cumulativeWeight: 0.2,
    };

    const res = framework.shortcutScfmStep(s2d, s1, s2, t, d, opts);
    assert.ok(res.dSBase !== null);
    for (let i = 0; i < s2d.length; i++) {
      assertClose(res.sTarget[i]!, 0.5 * (s1[i]! + s2[i]!), 1e-12, `sTarget[${i}]`);
    }
    assertClose(
      res.totalLoss,
      1.0 * res.scLoss + 0.3 * res.fmLoss + 0.2 * res.cumulativeLoss,
      1e-12,
      "shortcut totalLoss decomposition",
    );

    const eps = 1e-6;
    for (let i = 0; i < s2d.length; i++) {
      const p2d = [...s2d];
      const m2d = [...s2d];
      p2d[i] = p2d[i]! + eps;
      m2d[i] = m2d[i]! - eps;
      const fd2d =
        (framework.shortcutScfmStep(p2d, s1, s2, t, d, opts).totalLoss -
          framework.shortcutScfmStep(m2d, s1, s2, t, d, opts).totalLoss) /
        (2.0 * eps);
      assertClose(res.dS2d[i]!, fd2d, 1e-6, `shortcut dS2d[${i}]`);

      const pb = [...sBase];
      const mb = [...sBase];
      pb[i] = pb[i]! + eps;
      mb[i] = mb[i]! - eps;
      const fdBase =
        (framework.shortcutScfmStep(s2d, s1, s2, t, d, { ...opts, sBase: pb }).totalLoss -
          framework.shortcutScfmStep(s2d, s1, s2, t, d, { ...opts, sBase: mb }).totalLoss) /
        (2.0 * eps);
      assertClose(res.dSBase[i]!, fdBase, 1e-6, `shortcut dSBase[${i}]`);
    }

    // rl namespace parity without optional anchors
    const minimal = rl.shortcutScfmStep(s2d, s1, s2, t, d);
    assert.equal(minimal.dSBase, null);
    assert.equal(minimal.fmLoss, 0.0);
    assert.equal(minimal.cumulativeLoss, 0.0);

    // Validation errors: t + 2d > 1 and partial fmAnchor
    assert.throws(() => framework.shortcutScfmStep(s2d, s1, s2, 0.8, 0.25));
    assert.throws(() => framework.shortcutScfmStep(s2d, s1, s2, t, d, { sBase }));
  });

  it("grpoGuardRegulatedRatio dampens noisy timesteps and enforces asymmetric ratio bounds", () => {
    const noisyLogRatios = [-2.0, -0.5, 0.5, 2.0];
    const res = rl.grpoGuardRegulatedRatio(noisyLogRatios, {
      targetStd: 0.2,
      epsLow: 0.2,
      epsHigh: 0.28,
    });
    assertClose(res.rawMean, 0.0, 1e-12);
    assert.ok(res.rawStd > 1.0);
    assert.ok(res.normalizationScale > 1.0, "noisy timestep must be dampened");
    for (const r of res.regulatedRatios) {
      assert.ok(r >= 0.8 - 1e-12 && r <= 1.28 + 1e-12, `ratio ${r} outside [0.8, 1.28]`);
    }
    assert.ok(res.clipFraction > 0.0 && res.clipFraction <= 1.0);

    // Low-variance timestep with alwaysNormalize=false keeps normalizationScale == 1.0
    const calm = rl.grpoGuardRegulatedRatio([-0.02, 0.0, 0.02], {
      targetStd: 0.2,
      alwaysNormalize: false,
    });
    assertClose(calm.normalizationScale, 1.0, 1e-12);
    assertClose(calm.clipFraction, 0.0, 1e-12);

    // Centered + alwaysNormalize rescales low-variance deltas to targetStd
    const centered = rl.grpoGuardRegulatedRatio([0.98, 1.0, 1.02], {
      targetStd: 0.2,
      centerLogRatios: true,
      alwaysNormalize: true,
    });
    assert.ok(centered.normalizationScale < 1.0);
    assertClose(centered.normalizedLogRatios[1]!, 0.0, 1e-12);

    assert.throws(() => rl.grpoGuardRegulatedRatio([]));
    assert.throws(() => rl.grpoGuardRegulatedRatio([0.1], { epsLow: 1.0 }));
  });

  it("negativeWerReward computes exact Levenshtein -WER across edge cases", () => {
    assert.equal(rl.negativeWerReward([], []), 0.0);
    assert.equal(rl.negativeWerReward(["hello", "world"], ["hello", "world"]), 0.0);
    assert.equal(rl.negativeWerReward([], ["extra", "words"]), -2.0);
    assert.equal(rl.negativeWerReward(["hello", "world"], []), -1.0);
    // 1 substitution out of 4 reference words -> -0.25
    assertClose(
      rl.negativeWerReward(["the", "cat", "sat", "down"], ["the", "dog", "sat", "down"]),
      -0.25,
      1e-12,
    );
    // Excess insertions yield strictly < -1.0: edit dist 3 / ref len 2 = -1.5
    assertClose(
      rl.negativeWerReward(["a", "b"], ["a", "x", "y", "z", "b"]),
      -1.5,
      1e-12,
    );
  });

  it("reinflowStepLoss computes exact Gaussian SDE surrogate, entropy, KL, and FD-verified (dMu, dLogSigma)", () => {
    const mu = [
      [0.2, -0.5, 0.3],
      [-0.1, 0.4, -0.2],
    ];
    const logSigma = [
      [-0.7, -0.3, -0.5],
      [-0.4, -0.6, -0.2],
    ];
    const nextActions = [
      [0.35, -0.4, 0.1],
      [0.05, 0.25, -0.35],
    ];

    // First compute exact log-prob to set realistic oldLogProb nearby (unclipped regime)
    const probe = rl.reinflowStepLoss(mu, logSigma, nextActions, 0.0, 1.0, {
      entropyCoef: 0.02,
      klBeta: 0.05,
    });
    const oldLogProb = probe.totalLogProb - 0.05;
    const refLogProb = probe.totalLogProb + 0.1;
    const advantage = 1.4;
    const opts: rl.ReinFlowOptions = {
      refLogProb,
      clipLow: 0.2,
      clipHigh: 0.25,
      entropyCoef: 0.03,
      klBeta: 0.04,
      klKind: "k3",
    };

    const res = rl.reinflowStepLoss(mu, logSigma, nextActions, oldLogProb, advantage, opts);
    assert.equal(res.perStepLogProbs.length, 2);
    assert.equal(res.clipped, false);
    assertClose(res.importanceRatio, Math.exp(0.05), 1e-10);
    assertClose(
      res.totalLoss,
      res.policyLoss - 0.03 * res.entropy + 0.04 * res.klLoss,
      1e-12,
    );

    // Central finite-difference verification of BOTH dMu and dLogSigma
    const eps = 1e-6;
    for (let k = 0; k < mu.length; k++) {
      for (let d = 0; d < mu[k]!.length; d++) {
        const muP = mu.map((r) => [...r]);
        const muM = mu.map((r) => [...r]);
        muP[k]![d] = muP[k]![d]! + eps;
        muM[k]![d] = muM[k]![d]! - eps;
        const fdMu =
          (rl.reinflowStepLoss(muP, logSigma, nextActions, oldLogProb, advantage, opts).totalLoss -
            rl.reinflowStepLoss(muM, logSigma, nextActions, oldLogProb, advantage, opts).totalLoss) /
          (2.0 * eps);
        assertClose(res.dMu[k]![d]!, fdMu, 1e-5, `reinflow dMu[${k}][${d}]`);

        const lsP = logSigma.map((r) => [...r]);
        const lsM = logSigma.map((r) => [...r]);
        lsP[k]![d] = lsP[k]![d]! + eps;
        lsM[k]![d] = lsM[k]![d]! - eps;
        const fdLs =
          (rl.reinflowStepLoss(mu, lsP, nextActions, oldLogProb, advantage, opts).totalLoss -
            rl.reinflowStepLoss(mu, lsM, nextActions, oldLogProb, advantage, opts).totalLoss) /
          (2.0 * eps);
        assertClose(res.dLogSigma[k]![d]!, fdLs, 1e-5, `reinflow dLogSigma[${k}][${d}]`);
      }
    }

    // Clipped regime triggers clipped=true and zeroes policy gradient component
    const clipped = rl.reinflowStepLoss(mu, logSigma, nextActions, probe.totalLogProb - 1.5, 1.0, {
      clipLow: 0.2,
      clipHigh: 0.2,
      entropyCoef: 0.0,
      klBeta: 0.0,
    });
    assert.equal(clipped.clipped, true);
    for (const row of clipped.dMu) {
      for (const g of row) assertClose(g, 0.0, 1e-12);
    }

    // Out-of-bounds logSigma rejected
    assert.throws(() =>
      rl.reinflowStepLoss(mu, [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]], nextActions, oldLogProb, 1.0),
    );
  });

  it("fqlStep computes exact 3-term Flow Q-Learning losses and FD-verified (dVPred, dQPred, dA1Step)", () => {
    const baseInput: rl.FqlStepInput = {
      vPred: [0.5, -0.2, 0.8, 0.1],
      a0Noise: [-0.3, 0.4, -0.1, 0.2],
      a1Data: [0.6, -0.1, 0.5, 0.7],
      qPred: 1.35,
      reward: 0.8,
      done: false,
      nextTargetQ: 1.2,
      a1Step: [0.55, -0.15, 0.42, 0.68],
      aFlowSg: [0.58, -0.12, 0.48, 0.65],
      q1Step: 1.5,
      dQDa: [0.3, -0.4, 0.25, 0.6],
    };
    const opts: rl.FqlOptions = {
      gamma: 0.95,
      alphaDistill: 8.0,
      bcWeight: 1.2,
      criticWeight: 0.7,
      actorWeight: 0.9,
    };

    const res = rl.fqlStep(baseInput, opts);
    assertClose(res.tdTarget, 0.8 + 0.95 * 1.2, 1e-12, "tdTarget non-terminal");
    assertClose(res.tdError, baseInput.qPred - res.tdTarget, 1e-12, "tdError");
    assertClose(res.criticLoss, res.tdError * res.tdError, 1e-12, "criticLoss");
    assertClose(
      res.totalLoss,
      1.2 * res.bcLoss + 0.7 * res.criticLoss + 0.9 * res.actorLoss,
      1e-12,
      "fql totalLoss",
    );

    // Terminal transition zeros bootstrap term
    const term = rl.fqlStep({ ...baseInput, done: true }, opts);
    assertClose(term.tdTarget, baseInput.reward, 1e-12, "tdTarget terminal");

    // Central finite-difference verification of dVPred, dQPred, and dA1Step
    const eps = 1e-6;
    for (let i = 0; i < baseInput.vPred.length; i++) {
      const vpP = [...baseInput.vPred];
      const vpM = [...baseInput.vPred];
      vpP[i] = vpP[i]! + eps;
      vpM[i] = vpM[i]! - eps;
      const fdV =
        (rl.fqlStep({ ...baseInput, vPred: vpP }, opts).totalLoss -
          rl.fqlStep({ ...baseInput, vPred: vpM }, opts).totalLoss) /
        (2.0 * eps);
      assertClose(res.dVPred[i]!, fdV, 1e-6, `fql dVPred[${i}]`);

      const aP = [...baseInput.a1Step];
      const aM = [...baseInput.a1Step];
      aP[i] = aP[i]! + eps;
      aM[i] = aM[i]! - eps;
      // Linearize q1Step along dQDa to verify total actor gradient -dQDa + alpha * d(distill)/da
      const qP = baseInput.q1Step + baseInput.dQDa[i]! * eps;
      const qM = baseInput.q1Step - baseInput.dQDa[i]! * eps;
      const fdA =
        (rl.fqlStep({ ...baseInput, a1Step: aP, q1Step: qP }, opts).totalLoss -
          rl.fqlStep({ ...baseInput, a1Step: aM, q1Step: qM }, opts).totalLoss) /
        (2.0 * eps);
      assertClose(res.dA1Step[i]!, fdA, 1e-6, `fql dA1Step[${i}]`);
    }

    const fdQ =
      (rl.fqlStep({ ...baseInput, qPred: baseInput.qPred + eps }, opts).totalLoss -
        rl.fqlStep({ ...baseInput, qPred: baseInput.qPred - eps }, opts).totalLoss) /
      (2.0 * eps);
    assertClose(res.dQPred, fdQ, 1e-6, "fql dQPred");

    // Validation rejections
    assert.throws(() => rl.fqlStep({ ...baseInput, vPred: [0.1] }, opts));
    assert.throws(() => rl.fqlStep(baseInput, { gamma: 1.5 }));
  });
});
