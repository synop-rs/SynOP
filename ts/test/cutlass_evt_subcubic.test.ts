import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  Tensor,
  compute,
  serve,
  cuteSwizzleOffset,
  evtMatmul,
  subcubicSelectPlan,
  subcubicMatmul,
  subcubicMatmulSwigluFused,
  subcubicDyadicEvictionOrder,
} from "../src/index.js";

function assertClose(actual: number, expected: number, tol = 1e-4, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${msg ?? "value"}: expected ${expected} ± ${tol}, got ${actual}`,
  );
}

function pseudoF32(len: number, seed: number, scale = 1.0): Float32Array {
  let state = BigInt(seed) * 6364136223846793005n + 1n;
  const mask64 = (1n << 64n) - 1n;
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    state = (state * 6364136223846793005n + 1442695040888963407n) & mask64;
    const u = Number(state >> 33n) / 2147483648.0;
    out[i] = (u - 0.5) * 2.0 * scale;
  }
  return out;
}

function refMatmul(
  a: Float32Array,
  b: Float32Array,
  m: number,
  k: number,
  n: number,
  transposeB = false,
): Float64Array {
  const out = new Float64Array(m * n);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0.0;
      for (let p = 0; p < k; p++) {
        const bv = transposeB ? b[j * k + p]! : b[p * n + j]!;
        sum += a[i * k + p]! * bv;
      }
      out[i * n + j] = sum;
    }
  }
  return out;
}

function silu(x: number): number {
  return x / (1.0 + Math.exp(-x));
}

function geluTanh(x: number): number {
  const inner = 0.7978845608 * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1.0 + Math.tanh(inner));
}

function roundBf16Rne(x: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = x;
  const bits = u32[0]!;
  if ((bits & 0x7f80_0000) === 0x7f80_0000) {
    return f32[0]!;
  }
  const lsb = (bits >>> 16) & 1;
  const roundingBias = 0x7fff + lsb;
  u32[0] = ((bits + roundingBias) >>> 16) << 16;
  return f32[0]!;
}

function maxAbsDiff(got: Float32Array, want: Float64Array | Float32Array): number {
  assert.equal(got.length, want.length);
  let mx = 0.0;
  for (let i = 0; i < got.length; i++) {
    const d = Math.abs(got[i]! - want[i]!);
    if (d > mx) mx = d;
  }
  return mx;
}

describe("CUTLASS 3.x CuTe Swizzle, Composable EVT & SubCubic-LLM (arXiv:2612.40290)", () => {
  it("cuteSwizzleOffset matches exact XOR formula, involution, bijection, and rejects invalid params", () => {
    assert.equal(cuteSwizzleOffset, compute.cuteSwizzleOffset);

    // Identity Swizzle<0, 0, 0>
    for (let off = 0; off < 128; off++) {
      assert.equal(cuteSwizzleOffset(0, 0, 0, off), off);
    }

    // Standard CUTLASS 128B bank-conflict-free presets: F16 (3,3,3), FP8 (3,4,3), F32 (3,2,3)
    const presets: readonly [number, number, number][] = [
      [3, 3, 3],
      [3, 4, 3],
      [3, 2, 3],
      [2, 3, 4],
    ];
    for (const [bBits, mBase, sShift] of presets) {
      const domain = 1 << (bBits + mBase + sShift);
      const seen = new Set<number>();
      const mask = (1 << bBits) - 1;
      for (let off = 0; off < domain; off++) {
        const sw = compute.cuteSwizzleOffset(bBits, mBase, sShift, off);
        const expected = off ^ (((off >>> (mBase + sShift)) & mask) << mBase);
        assert.equal(sw, expected, `Swizzle<${bBits},${mBase},${sShift}>(${off})`);
        // Exact involution: apply(apply(x)) == x
        assert.equal(
          cuteSwizzleOffset(bBits, mBase, sShift, sw),
          off,
          `involution failed for <${bBits},${mBase},${sShift}>(${off})`,
        );
        seen.add(sw);
      }
      assert.equal(seen.size, domain, `Swizzle<${bBits},${mBase},${sShift}> must be a bijection`);
    }

    // Validation rejections
    assert.throws(() => cuteSwizzleOffset(3, 3, 2, 16)); // sShift < bBits breaks involution
    assert.throws(() => cuteSwizzleOffset(3, 3, 3, -1)); // negative offset
    assert.throws(() => cuteSwizzleOffset(-1, 3, 3, 0)); // negative bBits
    assert.throws(() => cuteSwizzleOffset(3, 40, 40, 0)); // bit shift overflow
  });

  it("evtMatmul fuses transposeB, bias, residual, alpha/beta, all 5 activations, and roundBf16", () => {
    assert.equal(evtMatmul, compute.evtMatmul);

    const m = 13;
    const k = 17;
    const n = 12; // even so swiglu_interleaved can reuse the same B shape
    const aArr = pseudoF32(m * k, 11, 0.5);
    const bArr = pseudoF32(k * n, 12, 0.5);
    const bTArr = pseudoF32(n * k, 13, 0.5);
    const resArr = pseudoF32(m * n, 14, 0.5);
    const biasArr = pseudoF32(n, 15, 0.25);

    using a = Tensor.fromFloat32Array(aArr, [m, k]);
    using b = Tensor.fromFloat32Array(bArr, [k, n]);
    using bT = Tensor.fromFloat32Array(bTArr, [n, k]);
    using residual = Tensor.fromFloat32Array(resArr, [m, n]);
    using bias = Tensor.fromFloat32Array(biasArr, [n]);

    // 1. Default plain matmul + transposeB
    using plain = evtMatmul(a, b);
    assert.deepEqual(plain.shape, [m, n]);
    assert.ok(maxAbsDiff(plain.toFloat32Array(), refMatmul(aArr, bArr, m, k, n, false)) < 1e-5);

    using transposed = compute.evtMatmul(a, bT, { transposeB: true, alpha: 1.5 });
    const refT = refMatmul(aArr, bTArr, m, k, n, true);
    const refTScaled = new Float64Array(refT.length);
    for (let i = 0; i < refT.length; i++) refTScaled[i] = 1.5 * refT[i]!;
    assert.ok(maxAbsDiff(transposed.toFloat32Array(), refTScaled) < 1e-5);

    // 2. LinearComb(alpha, accum, beta, residual) + bias + activations (none, relu, gelu, silu)
    const mm = refMatmul(aArr, bArr, m, k, n, false);
    const alpha = 0.75;
    const beta = 1.25;
    const activations: readonly ("none" | "relu" | "gelu" | "silu")[] = [
      "none",
      "relu",
      "gelu",
      "silu",
    ];
    for (const act of activations) {
      using out = evtMatmul(a, b, { bias, residual, alpha, beta, activation: act });
      assert.deepEqual(out.shape, [m, n]);
      const got = out.toFloat32Array();
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          const idx = i * n + j;
          let v = alpha * mm[idx]! + beta * resArr[idx]! + biasArr[j]!;
          if (act === "relu") v = Math.max(0.0, v);
          else if (act === "gelu") v = geluTanh(v);
          else if (act === "silu") v = silu(v);
          assertClose(got[idx]!, v, 1e-5, `evtMatmul(${act})[${i},${j}]`);
        }
      }
    }

    // 3. Default beta = 1.0 when residual is supplied without explicit beta
    using defaultBetaOut = evtMatmul(a, b, { residual });
    const defaultBetaGot = defaultBetaOut.toFloat32Array();
    for (let idx = 0; idx < m * n; idx++) {
      assertClose(defaultBetaGot[idx]!, mm[idx]! + resArr[idx]!, 1e-5, `defaultBeta[${idx}]`);
    }

    // 4. Register-fused swiglu_interleaved with transposeB, bias, and roundBf16
    const dFf = n / 2;
    using swigluOut = evtMatmul(a, bT, {
      transposeB: true,
      bias,
      activation: "swiglu_interleaved",
    });
    assert.deepEqual(swigluOut.shape, [m, dFf]);
    const swigluGot = swigluOut.toFloat32Array();
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < dFf; j++) {
        const up = refT[i * n + 2 * j]! + biasArr[2 * j]!;
        const gate = refT[i * n + 2 * j + 1]! + biasArr[2 * j + 1]!;
        assertClose(swigluGot[i * dFf + j]!, silu(gate) * up, 1e-5, `evtSwiGlu[${i},${j}]`);
      }
    }

    using swigluBf16 = evtMatmul(a, bT, {
      transposeB: true,
      bias,
      activation: "swiglu_interleaved",
      roundBf16: true,
    });
    const bf16Got = swigluBf16.toFloat32Array();
    for (let i = 0; i < bf16Got.length; i++) {
      assertClose(bf16Got[i]!, roundBf16Rne(swigluGot[i]!), 1e-6, `evtSwiGluBf16[${i}]`);
    }

    // 4b. Post-SwiGLU residual [M, D_ff] + post-SwiGLU bias [D_ff] with alpha/beta
    const postResArr = pseudoF32(m * dFf, 16, 0.4);
    const postBiasArr = pseudoF32(dFf, 17, 0.2);
    using postRes = Tensor.fromFloat32Array(postResArr, [m, dFf]);
    using postBias = Tensor.fromFloat32Array(postBiasArr, [dFf]);
    using swigluPost = evtMatmul(a, bT, {
      transposeB: true,
      residual: postRes,
      bias: postBias,
      alpha: 0.8,
      beta: 0.5,
      activation: "swiglu_interleaved",
    });
    assert.deepEqual(swigluPost.shape, [m, dFf]);
    const swigluPostGot = swigluPost.toFloat32Array();
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < dFf; j++) {
        const up = refT[i * n + 2 * j]!;
        const gate = refT[i * n + 2 * j + 1]!;
        const sw = silu(gate) * up;
        const want = 0.8 * sw + 0.5 * postResArr[i * dFf + j]! + postBiasArr[j]!;
        assertClose(swigluPostGot[i * dFf + j]!, want, 1e-5, `evtSwiGluPost[${i},${j}]`);
      }
    }

    // 5. Validation rejections
    assert.throws(() =>
      evtMatmul(a, b, { activation: "invalid_act" as "none" }),
    );
    assert.throws(() => evtMatmul(a, b, { alpha: Number.NaN }));
    assert.throws(() => evtMatmul(a, b, { residual, beta: Number.POSITIVE_INFINITY }));
    using oddB = Tensor.zeros([k, 5]);
    assert.throws(() => evtMatmul(a, oddB, { activation: "swiglu_interleaved" }));
    using badBias = Tensor.zeros([n + 1]);
    assert.throws(() => evtMatmul(a, b, { bias: badBias }));
  });

  it("subcubicSelectPlan routes Cubic / SW1 / SW2 and hardware-exact CUTLASS mainloop schedules", () => {
    assert.equal(subcubicSelectPlan, compute.subcubicSelectPlan);

    // Default CPU thresholds: cubic < 256, sw1 in [256, 2048), sw2 >= 2048
    const pCubic = subcubicSelectPlan(128, 512, 512);
    assert.equal(pCubic.m, 128);
    assert.equal(pCubic.n, 512);
    assert.equal(pCubic.k, 512);
    assert.equal(pCubic.recursion, "cubic");
    assertClose(pCubic.theoreticalFlopRatio, 1.0, 1e-12);
    assert.equal(pCubic.subGemmCount, 1);
    assert.equal(pCubic.k1Count, 0);
    assert.equal(pCubic.k4Count, 0);
    assert.equal(pCubic.mainloopSchedule, "cpu_tiled");
    assert.equal(pCubic.precision, "fp32");
    assert.equal(pCubic.preservesBf16Output, false);
    assert.equal(pCubic.enablePermutation, false);

    const pSw1 = compute.subcubicSelectPlan(512, 1024, 512, {
      precision: "bf16",
      enablePermutation: true,
    });
    assert.equal(pSw1.recursion, "sw_level1");
    assertClose(pSw1.theoreticalFlopRatio, 0.875, 1e-12);
    assert.equal(pSw1.subGemmCount, 7);
    assert.equal(pSw1.k1Count, 1);
    assert.equal(pSw1.k4Count, 6);
    assert.equal(pSw1.precision, "bf16");
    assert.equal(pSw1.preservesBf16Output, true);
    assert.equal(pSw1.enablePermutation, true);

    const pSw2Hopper = subcubicSelectPlan(4096, 4096, 4096, {
      precision: "fp8_e4m3_bf16_out",
      cudaSmMajor: 9,
      cudaSmMinor: 0,
    });
    assert.equal(pSw2Hopper.recursion, "sw_level2");
    assertClose(pSw2Hopper.theoreticalFlopRatio, 49.0 / 64.0, 1e-12);
    assert.equal(pSw2Hopper.subGemmCount, 49);
    assert.equal(pSw2Hopper.k1Count, 8);
    assert.equal(pSw2Hopper.k4Count, 48);
    assert.equal(pSw2Hopper.mainloopSchedule, "warp_specialized_tma_wgmma");
    assert.equal(pSw2Hopper.precision, "fp8_e4m3_bf16_out");

    // Verify ISA-exact GPU schedule boundaries: SM89 Ada, SM100 Blackwell DC, SM120 Blackwell WS
    assert.equal(
      subcubicSelectPlan(256, 256, 256, { cudaSmMajor: 8, cudaSmMinor: 9 }).mainloopSchedule,
      "multi_stage_cp_async",
    );
    assert.equal(
      subcubicSelectPlan(256, 256, 256, { cudaSmMajor: 10, cudaSmMinor: 0 }).mainloopSchedule,
      "tcgen05_tmem",
    );
    assert.equal(
      subcubicSelectPlan(256, 256, 256, { cudaSmMajor: 12, cudaSmMinor: 0 }).mainloopSchedule,
      "block_scaled_mma",
    );

    // Explicit recursion & custom thresholds
    const forced = subcubicSelectPlan(16, 16, 16, {
      recursion: "sw_level1",
      precision: "fp4_e2m1_bf16_out",
    });
    assert.equal(forced.recursion, "sw_level1");
    assert.equal(forced.precision, "fp4_e2m1_bf16_out");

    const customCut = subcubicSelectPlan(64, 64, 64, {
      cubicCutoffMinDim: 16,
      sw2MinDim: 64,
    });
    assert.equal(customCut.recursion, "sw_level2");

    // Validation rejections
    assert.throws(() => subcubicSelectPlan(0, 64, 64));
    assert.throws(() => subcubicSelectPlan(-8, 64, 64));
    assert.throws(() => subcubicSelectPlan(64, 64, 64, { cudaSmMinor: 0 }));
    assert.throws(() =>
      subcubicSelectPlan(64, 64, 64, { recursion: "sw_level3" as "auto" }),
    );
    assert.throws(() =>
      subcubicSelectPlan(64, 64, 64, { precision: "int2" as "fp32" }),
    );
    assert.throws(() => subcubicSelectPlan(64, 64, 64, { seed: -1n }));
  });

  it("subcubicMatmul achieves exact FP32 SW1/SW2 parity (even & odd) and controls low-precision outlier error", () => {
    assert.equal(subcubicMatmul, compute.subcubicMatmul);

    // 1. Exact FP32 parity across Cubic, SW1, SW2 on even and odd dimensions, with & without permutation
    const cases: readonly { m: number; k: number; n: number; rec: "cubic" | "sw_level1" | "sw_level2" }[] = [
      { m: 16, k: 16, n: 16, rec: "cubic" },
      { m: 16, k: 16, n: 16, rec: "sw_level1" },
      { m: 17, k: 13, n: 19, rec: "sw_level1" },
      { m: 32, k: 32, n: 32, rec: "sw_level2" },
      { m: 35, k: 29, n: 33, rec: "sw_level2" },
    ];
    for (const tc of cases) {
      const aArr = pseudoF32(tc.m * tc.k, 100 + tc.m, 0.75);
      const bArr = pseudoF32(tc.k * tc.n, 200 + tc.n, 0.75);
      const ref = refMatmul(aArr, bArr, tc.m, tc.k, tc.n, false);
      using a = Tensor.fromFloat32Array(aArr, [tc.m, tc.k]);
      using b = Tensor.fromFloat32Array(bArr, [tc.k, tc.n]);

      for (const enablePermutation of [false, true]) {
        using out = subcubicMatmul(a, b, {
          recursion: tc.rec,
          precision: "fp32",
          enablePermutation,
          seed: 42n,
        });
        assert.deepEqual(out.shape, [tc.m, tc.n]);
        const err = maxAbsDiff(out.toFloat32Array(), ref);
        assert.ok(
          err < 1e-4,
          `subcubicMatmul(${tc.rec}, ${tc.m}x${tc.k}x${tc.n}, perm=${enablePermutation}) err=${err}`,
        );
      }
    }

    // 2. Low-precision BF16, FP8+BF16Out, FP4+BF16Out bounded accuracy on normalized activations/weights
    const m = 32;
    const k = 32;
    const n = 32;
    const aNormArr = pseudoF32(m * k, 601, 1.0 / Math.sqrt(k));
    const bNormArr = pseudoF32(k * n, 602, 0.06);
    const refNorm = refMatmul(aNormArr, bNormArr, m, k, n, false);
    using aNorm = Tensor.fromFloat32Array(aNormArr, [m, k]);
    using bNorm = Tensor.fromFloat32Array(bNormArr, [k, n]);

    for (const precision of ["bf16", "fp8_e4m3_bf16_out", "fp4_e2m1_bf16_out"] as const) {
      using out = subcubicMatmul(aNorm, bNorm, {
        recursion: "sw_level1",
        precision,
        enablePermutation: true,
        seed: 77n,
      });
      const got = out.toFloat32Array();
      assert.ok(got.every((v) => Number.isFinite(v)), `${precision} must stay finite`);
      const err = maxAbsDiff(got, refNorm);
      const bound = precision === "fp4_e2m1_bf16_out" ? 0.15 : 1e-2;
      assert.ok(err < bound, `${precision} normalized err=${err} >= ${bound}`);
    }

    // 3. Heavy-tailed quadrant outlier matrix: energy-balanced permutation cuts C11 cancellation error
    const aHeavy = pseudoF32(m * k, 701, 0.05);
    const bHeavy = pseudoF32(k * n, 702, 0.05);
    for (let r = 0; r < m / 2; r++) {
      for (let c = 0; c < k / 2; c++) {
        aHeavy[r * k + c] = aHeavy[r * k + c]! * 120.0;
      }
    }
    for (let r = 0; r < k / 2; r++) {
      for (let c = 0; c < n / 2; c++) {
        bHeavy[r * n + c] = bHeavy[r * n + c]! * 120.0;
      }
    }
    const refHeavy = refMatmul(aHeavy, bHeavy, m, k, n, false);
    using aH = Tensor.fromFloat32Array(aHeavy, [m, k]);
    using bH = Tensor.fromFloat32Array(bHeavy, [k, n]);

    const c11Err = (cand: Float32Array): number => {
      let mx = 0.0;
      for (let r = m / 2; r < m; r++) {
        for (let c = n / 2; c < n; c++) {
          const idx = r * n + c;
          const d = Math.abs(cand[idx]! - refHeavy[idx]!);
          if (d > mx) mx = d;
        }
      }
      return mx;
    };

    for (const precision of ["bf16", "fp8_e4m3_bf16_out"] as const) {
      using noPerm = subcubicMatmul(aH, bH, {
        recursion: "sw_level1",
        precision,
        enablePermutation: false,
      });
      using withPerm = subcubicMatmul(aH, bH, {
        recursion: "sw_level1",
        precision,
        enablePermutation: true,
      });
      const eNo = c11Err(noPerm.toFloat32Array());
      const eYes = c11Err(withPerm.toFloat32Array());
      assert.ok(
        eYes < eNo,
        `${precision} balanced permutation must reduce C11 error: perm=${eYes} vs noperm=${eNo}`,
      );
    }

    // 4. Deterministic seed reproducibility & validation rejection
    using r1 = subcubicMatmul(aNorm, bNorm, { recursion: "sw_level1", enablePermutation: true, seed: 999 });
    using r2 = subcubicMatmul(aNorm, bNorm, { recursion: "sw_level1", enablePermutation: true, seed: 999n });
    assert.deepEqual(Array.from(r1.toFloat32Array()), Array.from(r2.toFloat32Array()));

    using badB = Tensor.zeros([k + 1, n]);
    assert.throws(() => subcubicMatmul(aNorm, badB));
    using bad1d = Tensor.zeros([k]);
    assert.throws(() => subcubicMatmul(bad1d, bNorm));
  });

  it("subcubicMatmulSwigluFused matches silu(x @ wGate) * (x @ wUp) across Cubic, SW1, SW2, even & odd D_ff", () => {
    assert.equal(subcubicMatmulSwigluFused, compute.subcubicMatmulSwigluFused);

    const cases: readonly { m: number; k: number; dFf: number; rec: "cubic" | "sw_level1" | "sw_level2" }[] = [
      { m: 12, k: 14, dFf: 9, rec: "cubic" },
      { m: 16, k: 16, dFf: 16, rec: "sw_level1" },
      { m: 17, k: 13, dFf: 11, rec: "sw_level1" },
      { m: 33, k: 29, dFf: 17, rec: "sw_level2" },
    ];

    for (const tc of cases) {
      const xArr = pseudoF32(tc.m * tc.k, 801 + tc.m, 0.5);
      const upArr = pseudoF32(tc.k * tc.dFf, 802 + tc.dFf, 0.5);
      const gateArr = pseudoF32(tc.k * tc.dFf, 803 + tc.k, 0.5);
      const refUp = refMatmul(xArr, upArr, tc.m, tc.k, tc.dFf, false);
      const refGate = refMatmul(xArr, gateArr, tc.m, tc.k, tc.dFf, false);
      const want = new Float64Array(tc.m * tc.dFf);
      for (let i = 0; i < want.length; i++) {
        want[i] = silu(refGate[i]!) * refUp[i]!;
      }

      using x = Tensor.fromFloat32Array(xArr, [tc.m, tc.k]);
      using wUp = Tensor.fromFloat32Array(upArr, [tc.k, tc.dFf]);
      using wGate = Tensor.fromFloat32Array(gateArr, [tc.k, tc.dFf]);

      for (const enablePermutation of [false, true]) {
        using out = subcubicMatmulSwigluFused(x, wUp, wGate, {
          recursion: tc.rec,
          precision: "fp32",
          enablePermutation,
          seed: 1234n,
        });
        assert.deepEqual(out.shape, [tc.m, tc.dFf]);
        const err = maxAbsDiff(out.toFloat32Array(), want);
        assert.ok(
          err < 1e-4,
          `subcubicMatmulSwigluFused(${tc.rec}, ${tc.m}x${tc.k}x${tc.dFf}, perm=${enablePermutation}) err=${err}`,
        );
      }
    }

    // Low-precision BF16 & FP8+BF16Out fused SwiGLU stay accurate and preserve BF16 output rounding
    const m = 18;
    const k = 20;
    const dFf = 15;
    const xArr = pseudoF32(m * k, 901, 0.25);
    const upArr = pseudoF32(k * dFf, 902, 0.25);
    const gateArr = pseudoF32(k * dFf, 903, 0.25);
    const refUp = refMatmul(xArr, upArr, m, k, dFf, false);
    const refGate = refMatmul(xArr, gateArr, m, k, dFf, false);
    const want = new Float64Array(m * dFf);
    for (let i = 0; i < want.length; i++) want[i] = silu(refGate[i]!) * refUp[i]!;

    using x = Tensor.fromFloat32Array(xArr, [m, k]);
    using wUp = Tensor.fromFloat32Array(upArr, [k, dFf]);
    using wGate = Tensor.fromFloat32Array(gateArr, [k, dFf]);

    for (const precision of ["bf16", "fp8_e4m3_bf16_out"] as const) {
      using out = compute.subcubicMatmulSwigluFused(x, wUp, wGate, {
        recursion: "sw_level1",
        precision,
        enablePermutation: true,
      });
      const got = out.toFloat32Array();
      assert.ok(maxAbsDiff(got, want) < 2e-2, `fused SwiGLU ${precision} err too large`);
      // Output values are exact BF16-rounded values
      for (let i = 0; i < got.length; i++) {
        assert.equal(got[i], roundBf16Rne(got[i]!), `expected BF16-preserved output at ${i}`);
      }
    }

    // Validation rejections
    using wrongGate = Tensor.zeros([k, dFf + 1]);
    assert.throws(() => subcubicMatmulSwigluFused(x, wUp, wrongGate));
    using wrongX = Tensor.zeros([m, k + 1]);
    assert.throws(() => subcubicMatmulSwigluFused(wrongX, wUp, wGate));
  });

  it("subcubicDyadicEvictionOrder returns exact BFS midpoint permutations and rejects negative counts", () => {
    assert.equal(subcubicDyadicEvictionOrder, serve.subcubicDyadicEvictionOrder);

    assert.deepEqual(subcubicDyadicEvictionOrder(0), []);
    assert.deepEqual(subcubicDyadicEvictionOrder(1), [0]);
    assert.deepEqual(subcubicDyadicEvictionOrder(2), [1, 0]);
    assert.deepEqual(subcubicDyadicEvictionOrder(4), [2, 1, 3, 0]);
    assert.deepEqual(subcubicDyadicEvictionOrder(7), [3, 1, 5, 0, 2, 4, 6]);
    assert.deepEqual(subcubicDyadicEvictionOrder(8), [4, 2, 6, 1, 3, 5, 7, 0]);

    // Exhaustive permutation & midpoint invariant check for n = 1..64
    for (let n = 1; n <= 64; n++) {
      const order = serve.subcubicDyadicEvictionOrder(n);
      assert.equal(order.length, n);
      assert.equal(order[0], Math.floor(n / 2), `n=${n} must evict global midpoint first`);
      const sorted = [...order].sort((a, b) => a - b);
      for (let i = 0; i < n; i++) {
        assert.equal(sorted[i], i, `n=${n} must be an exact permutation of 0..${n}`);
      }
    }

    // Validation rejection
    assert.throws(() => subcubicDyadicEvictionOrder(-1));
  });
});
