import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  diagnostics,
  JacobianLens,
  GradientChecker,
  NormChecker,
  DiagnosticsSuite,
  diagJacobianExactMatrix,
  diagJacobianMatrixFree,
  diagJacobianDynamicalIsometry,
  diagJacobianSensitivity,
  diagGradCheckScalar,
  diagGradCheckAdjoint,
  diagGradCheckHessianSymmetry,
  diagTensorNorms,
} from "../src/index.js";

function matVec(mat: readonly number[], rows: number, cols: number, x: readonly number[]): number[] {
  const out = new Array<number>(rows).fill(0);
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    const rowOff = r * cols;
    for (let c = 0; c < cols; c++) {
      sum += (mat[rowOff + c] ?? 0) * (x[c] ?? 0);
    }
    out[r] = sum;
  }
  return out;
}

function matTransposeVec(
  mat: readonly number[],
  rows: number,
  cols: number,
  u: readonly number[],
): number[] {
  const out = new Array<number>(cols).fill(0);
  for (let c = 0; c < cols; c++) {
    let sum = 0;
    for (let r = 0; r < rows; r++) {
      sum += (mat[r * cols + c] ?? 0) * (u[r] ?? 0);
    }
    out[c] = sum;
  }
  return out;
}

describe("Layer 3b Deep Diagnostics Suite (synop_inspect)", () => {
  it("exports all diagnostics classes and helpers on top-level and diagnostics namespace", () => {
    assert.equal(JacobianLens, diagnostics.JacobianLens);
    assert.equal(GradientChecker, diagnostics.GradientChecker);
    assert.equal(NormChecker, diagnostics.NormChecker);
    assert.equal(DiagnosticsSuite, diagnostics.DiagnosticsSuite);
    assert.equal(diagJacobianExactMatrix, diagnostics.diagJacobianExactMatrix);
    assert.equal(diagJacobianMatrixFree, diagnostics.diagJacobianMatrixFree);
    assert.equal(diagJacobianDynamicalIsometry, diagnostics.diagJacobianDynamicalIsometry);
    assert.equal(diagJacobianSensitivity, diagnostics.diagJacobianSensitivity);
    assert.equal(diagGradCheckScalar, diagnostics.diagGradCheckScalar);
    assert.equal(diagGradCheckAdjoint, diagnostics.diagGradCheckAdjoint);
    assert.equal(diagGradCheckHessianSymmetry, diagnostics.diagGradCheckHessianSymmetry);
    assert.equal(diagTensorNorms, diagnostics.diagTensorNorms);
  });

  describe("JacobianLens", () => {
    it("computes exact singular values and sensitivity map for a rectangular Jacobian", () => {
      // 3x2 matrix with orthogonal columns of norms 4.0 and 1.5
      // Col 0 = [4, 0, 0], Col 1 = [0, 0.9, 1.2] -> ||col1|| = 1.5
      const jac = [4.0, 0.0, 0.0, 0.9, 0.0, 1.2];
      const spec = JacobianLens.analyzeExactMatrix(jac, 3, 2);

      assert.equal(spec.isExact, true);
      assert.equal(spec.outDim, 3);
      assert.equal(spec.inDim, 2);
      assert.equal(spec.singularValues.length, 2);
      assert.ok(Math.abs(spec.sigmaMax - 4.0) < 1e-10, `sigmaMax=${spec.sigmaMax}`);
      assert.ok(Math.abs(spec.sigmaMin - 1.5) < 1e-10, `sigmaMin=${spec.sigmaMin}`);
      assert.ok(
        Math.abs(spec.conditionNumber - 4.0 / 1.5) < 1e-10,
        `cond=${spec.conditionNumber}`,
      );
      const expectedFroSq = 16.0 + 2.25;
      assert.ok(Math.abs(spec.frobeniusNormSq - expectedFroSq) < 1e-10);
      assert.ok(Math.abs(spec.stableRank - expectedFroSq / 16.0) < 1e-10);
      assert.ok(spec.effectiveRank > 1.0 && spec.effectiveRank < 2.0);

      const sens = JacobianLens.sensitivityFromMatrix(jac, 3, 2, 1);
      assert.equal(sens.inDim, 2);
      assert.equal(sens.outDim, 3);
      assert.ok(Math.abs((sens.inputL2Sensitivities[0] ?? 0) - 4.0) < 1e-12);
      assert.ok(Math.abs((sens.inputL2Sensitivities[1] ?? 0) - 1.5) < 1e-12);
      assert.equal(sens.topInfluentialInputs.length, 1);
      assert.equal(sens.topInfluentialInputs[0]?.inputIndex, 0);
      assert.ok(Math.abs((sens.topInfluentialInputs[0]?.l2Sensitivity ?? 0) - 4.0) < 1e-12);
    });

    it("runs matrix-free JVP/VJP spectral analysis synchronously via JS callbacks", () => {
      const inDim = 4;
      const outDim = 4;
      // Diagonal matrix diag(6, 3, 1.5, 0.5)
      const diag = [6.0, 3.0, 1.5, 0.5];
      let jvpCalls = 0;
      let vjpCalls = 0;

      const lens = new JacobianLens({
        powerIters: 40,
        topK: 3,
        hutchinsonProbes: 64,
        seed: 0x123456n,
      });
      const spec = lens.analyzeMatrixFree(
        inDim,
        outDim,
        (v) => {
          jvpCalls++;
          return v.map((x, i) => x * (diag[i] ?? 0));
        },
        (u) => {
          vjpCalls++;
          return Float64Array.from(u, (x, i) => x * (diag[i] ?? 0));
        },
      );

      assert.equal(spec.isExact, false);
      assert.ok(jvpCalls > 0 && vjpCalls > 0);
      assert.equal(spec.singularValues.length, 3);
      assert.ok(Math.abs(spec.sigmaMax - 6.0) < 1e-4, `sigmaMax=${spec.sigmaMax}`);
      assert.ok(
        Math.abs((spec.singularValues[1] ?? 0) - 3.0) < 1e-3,
        `sv1=${spec.singularValues[1]}`,
      );
      assert.ok(
        Math.abs((spec.singularValues[2] ?? 0) - 1.5) < 1e-2,
        `sv2=${spec.singularValues[2]}`,
      );
    });

    it("detects vanishing and exploding layers in a 4-layer Dynamical Isometry profile", () => {
      const dim = 4;
      const makeScaledLayer = (layerName: string, scale: number) => ({
        layerName,
        inDim: dim,
        outDim: dim,
        jvpFn: (v: number[]) => v.map((x) => x * scale),
        vjpFn: (u: number[]) => u.map((x) => x * scale),
      });

      const lens = new JacobianLens({
        vanishingThreshold: 1e-3,
        explodingThreshold: 1e2,
      });

      const profile = lens.analyzeDynamicalIsometry([
        makeScaledLayer("block0.healthy", 1.0),
        makeScaledLayer("block1.vanishing", 1e-4),
        makeScaledLayer("block2.healthy", 1.25),
        makeScaledLayer("block3.exploding", 250.0),
      ]);

      assert.equal(profile.layers.length, 4);
      assert.equal(profile.worstVanishingLayer, 1);
      assert.equal(profile.worstExplodingLayer, 3);
      assert.equal(profile.worstRankCollapseLayer ?? null, null);

      const expectedTotalLogGain =
        Math.log(1.0) + Math.log(1e-4) + Math.log(1.25) + Math.log(250.0);
      assert.ok(
        Math.abs(profile.totalLogGain - expectedTotalLogGain) < 1e-8,
        `totalLogGain=${profile.totalLogGain} vs ${expectedTotalLogGain}`,
      );
      assert.ok(Math.abs((profile.layers[1]?.sigmaMax ?? 0) - 1e-4) < 1e-12);
      assert.ok(Math.abs((profile.layers[3]?.sigmaMax ?? 0) - 250.0) < 1e-8);
    });
  });

  describe("GradientChecker", () => {
    it("demonstrates Richardson 4th-order accuracy vastly beats Central 2nd and Forward 1st", () => {
      // Smooth nonlinear scalar function: f(x) = sum_i (sin(x_i) + exp(0.5 * x_i) + x_i^4)
      const x = [0.7, -0.4, 1.1, 0.25];
      const f = (pt: number[]): number => {
        let sum = 0;
        for (const xi of pt) {
          sum += Math.sin(xi) + Math.exp(0.5 * xi) + xi ** 4;
        }
        return sum;
      };
      const analyticGrad = x.map((xi) => Math.cos(xi) + 0.5 * Math.exp(0.5 * xi) + 4 * xi ** 3);

      // Use a relatively coarse step h = 2e-2 so truncation-order differences O(h), O(h^2), O(h^4) shine
      const h = 2e-2;
      const forward = new GradientChecker({ method: "forward1st", eps: h, rtol: 1e-2, atol: 1e-2 })
        .checkScalarGrad(x, analyticGrad, f);
      const central = new GradientChecker({ method: "central2nd", eps: h, rtol: 1e-2, atol: 1e-2 })
        .checkScalarGrad(x, analyticGrad, f);
      const richardson = new GradientChecker({
        method: "richardson4th",
        eps: h,
        rtol: 1e-7,
        atol: 1e-8,
      }).checkScalarGrad(x, analyticGrad, f);

      assert.equal(forward.method, "Forward1st");
      assert.equal(central.method, "Central2nd");
      assert.equal(richardson.method, "Richardson4th");
      assert.equal(richardson.passed, true);
      assert.ok(
        richardson.maxAbsErr < 1e-9,
        `expected Richardson 4th error < 1e-9, got ${richardson.maxAbsErr}`,
      );
      assert.ok(
        richardson.maxAbsErr < central.maxAbsErr * 1e-4,
        `Richardson (${richardson.maxAbsErr}) should be >1e4x tighter than Central (${central.maxAbsErr})`,
      );
      assert.ok(
        central.maxAbsErr < forward.maxAbsErr * 1e-1,
        `Central (${central.maxAbsErr}) should beat Forward (${forward.maxAbsErr})`,
      );

      // Corrupt coordinate 2 and verify failure + exact worstIndex localization
      const buggyGrad = [...analyticGrad];
      buggyGrad[2] = (buggyGrad[2] ?? 0) + 0.25;
      const failed = diagGradCheckScalar(x, buggyGrad, f, { method: "richardson4th" });
      assert.equal(failed.passed, false);
      assert.equal(failed.worstIndex, 2);
      assert.ok(Math.abs(failed.maxAbsErr - 0.25) < 1e-5);
    });

    it("verifies valid VJP/JVP adjoints and catches a subtle transpose/sign bug", () => {
      // Non-square 3x4 Jacobian
      const rows = 3;
      const cols = 4;
      const J = [
        1.2, -0.5, 2.3, 0.7,
        -1.1, 0.4, 0.9, -1.8,
        0.3, 1.7, -0.6, 1.4,
      ];

      const checker = new GradientChecker({ adjointProbes: 16, rtol: 1e-9, atol: 1e-9 });
      const okRep = checker.checkAdjointVjpJvp(
        cols,
        rows,
        (v) => matVec(J, rows, cols, v),
        (u) => matTransposeVec(J, rows, cols, u),
      );
      assert.equal(okRep.passed, true);
      assert.equal(okRep.numProbes, 16);
      assert.ok(okRep.maxAbsErr < 1e-12, `maxAbsErr=${okRep.maxAbsErr}`);

      // Inject a bug into VJP: flip sign of one entry in J
      const Jbug = [...J];
      Jbug[5] = -(Jbug[5] ?? 0);
      const badRep = checker.checkAdjointVjpJvp(
        cols,
        rows,
        (v) => matVec(J, rows, cols, v),
        (u) => matTransposeVec(Jbug, rows, cols, u),
      );
      assert.equal(badRep.passed, false);
      assert.ok(badRep.maxAbsErr > 1e-2, `expected large adjoint error, got ${badRep.maxAbsErr}`);
      assert.notEqual(badRep.jvpDotAtWorst, badRep.vjpDotAtWorst);
    });

    it("checks Hessian symmetry, vector Jacobian, gradgrad HVP, and bitwise determinism", () => {
      const dim = 3;
      const symH = [
        2.0, 0.5, -0.3,
        0.5, 3.0, 0.8,
        -0.3, 0.8, 1.5,
      ];
      const asymH = [
        2.0, 0.5, -0.3,
        -0.5, 3.0, 0.8,
        -0.3, 0.8, 1.5,
      ];

      const checker = new GradientChecker({ rtol: 1e-7, atol: 1e-8 });
      const symRep = checker.checkHessianSymmetry(dim, (v) => matVec(symH, dim, dim, v));
      assert.equal(symRep.passed, true);
      assert.ok(symRep.maxAbsErr < 1e-12);

      const asymRep = checker.checkHessianSymmetry(dim, (v) => matVec(asymH, dim, dim, v));
      assert.equal(asymRep.passed, false);
      assert.ok(asymRep.maxAbsErr > 1e-2);

      // Gradgrad check for f(x) = 0.5 * x^T symH x -> grad(x) = symH x, H v = symH v
      const x = [0.4, -0.7, 1.2];
      const v = [1.0, -0.5, 0.25];
      const ggRep = checker.checkGradgrad(
        x,
        v,
        matVec(symH, dim, dim, v),
        (pt) => matVec(symH, dim, dim, pt),
      );
      assert.equal(ggRep.passed, true);

      // Bitwise determinism check
      const detRep = checker.checkDeterminism(() => [1.25, -2.5, 0.125]);
      assert.equal(detRep.bitwiseDeterministic, true);
      assert.equal(detRep.maxDrift, 0);
      assert.equal(detRep.nonFiniteCount, 0);
    });
  });

  describe("NormChecker", () => {
    it("computes 2D spectral norm, stable rank, and dynamic-range headroom on Float32Array", () => {
      // 4x4 diagonal matrix diag(5, 3, 1, 0.5)
      const mat = new Float32Array([
        5.0, 0.0, 0.0, 0.0,
        0.0, 3.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 0.5,
      ]);
      const metrics = diagTensorNorms(mat, { rows: 4, cols: 4, powerIters: 40 });
      assert.equal(metrics.numel, 16);
      assert.equal(metrics.hasNonFinite, false);
      assert.ok(Math.abs(metrics.l1Norm - 9.5) < 1e-5);
      const expectedFroSq = 25 + 9 + 1 + 0.25;
      assert.ok(Math.abs(metrics.l2Norm - Math.sqrt(expectedFroSq)) < 1e-5);
      assert.ok(Math.abs(metrics.linfNorm - 5.0) < 1e-5);
      assert.ok(metrics.spectralNorm !== null && metrics.spectralNorm !== undefined);
      assert.ok(
        Math.abs((metrics.spectralNorm ?? 0) - 5.0) < 1e-3,
        `spectralNorm=${metrics.spectralNorm}`,
      );
      assert.ok(
        Math.abs((metrics.stableRank ?? 0) - expectedFroSq / 25.0) < 1e-2,
        `stableRank=${metrics.stableRank}`,
      );
      assert.ok(metrics.fp8E4m3HeadroomDb > 30.0);

      // Verify overflow detection for FP8 E4M3 (> 448)
      const huge = NormChecker.computeTensorNorms([1000.0, 2.0, -3.0]);
      assert.ok(huge.fp8E4m3HeadroomDb < 0.0);
    });

    it("triggers Update-to-Weight ratio alerts and supports TC39 Symbol.dispose()", () => {
      let leakedRef: NormChecker | null = null;
      {
        using checker = new NormChecker();
        leakedRef = checker;

        const w = new Float32Array([1.0, 0.0, 0.0, 1.0]); // L2 = sqrt(2)
        const healthyUpdate = new Float32Array([1e-3, 0.0, 0.0, 1e-3]); // ratio = 1e-3 (healthy)
        const explosiveUpdate = new Float32Array([0.3, 0.0, 0.0, 0.3]); // ratio = 0.3 (> 0.1 critical)
        const stalledUpdate = new Float32Array([1e-7, 0.0, 0.0, 1e-7]); // ratio = 1e-7 (< 1e-5 warn)
        const grad = new Float32Array([0.1, 0.0, 0.0, 0.1]);

        const report = checker.observeStep(1, [
          {
            layerName: "layer0.healthy",
            pathId: 10,
            weights: w,
            rows: 2,
            cols: 2,
            grads: grad,
            updates: healthyUpdate,
          },
          {
            layerName: "layer1.explosive_update",
            pathId: 11,
            weights: w,
            rows: 2,
            cols: 2,
            grads: grad,
            updates: explosiveUpdate,
          },
          {
            layerName: "layer2.stalled_update",
            pathId: 12,
            weights: w,
            rows: 2,
            cols: 2,
            grads: grad,
            updates: stalledUpdate,
          },
        ]);

        assert.equal(report.step, 1);
        assert.equal(report.layers.length, 3);
        assert.equal(report.flowRatios.length, 2);
        assert.equal(report.hasCritical, true);
        assert.ok(Math.abs((report.layers[0]?.updateToWeightRatio ?? 0) - 1e-3) < 1e-5);
        assert.ok(Math.abs((report.layers[1]?.updateToWeightRatio ?? 0) - 0.3) < 1e-4);
        assert.ok(Math.abs((report.layers[2]?.updateToWeightRatio ?? 0) - 1e-7) < 1e-9);

        const critFinding = report.findings.find(
          (f) => f.category === "update_weight_ratio" && f.severity === "CRITICAL",
        );
        assert.ok(critFinding !== undefined, "expected CRITICAL update_weight_ratio finding");
        assert.equal(critFinding.pathId, 11);

        const stalledFinding = report.findings.find(
          (f) => f.category === "update_weight_ratio" && f.severity === "WARN",
        );
        assert.ok(stalledFinding !== undefined, "expected WARN stalled update_weight_ratio finding");
        assert.equal(stalledFinding.pathId, 12);
        assert.equal(checker.isDisposed, false);
      }

      assert.ok(leakedRef !== null);
      assert.equal(leakedRef.isDisposed, true);
      assert.throws(() => leakedRef?.globalClipSaturationRate(), /disposed/i);
    });
  });

  describe("DiagnosticsSuite", () => {
    it("exports RFC 8259 JSON, Markdown, self-contained SVG HTML, and disposes via [Symbol.dispose]()", () => {
      let suiteRef: DiagnosticsSuite | null = null;
      {
        using suite = new DiagnosticsSuite("synop-tiny-transformer");
        suiteRef = suite;
        assert.equal(suite.modelName, "synop-tiny-transformer");
        assert.equal(suite.isDisposed, false);

        suite.setStep(42);
        suite.observeLayer("attn.q_proj", new Float32Array([2, 0, 0, 1]), {
          pathId: 1,
          rows: 2,
          cols: 2,
          grads: new Float32Array([0.1, 0.05, -0.02, 0.08]),
          updates: new Float32Array([2e-3, 0, 0, 1e-3]),
        });
        suite.observeLayer("mlp.fc_out", new Float32Array([1, 0, 0, 1]), {
          pathId: 2,
          rows: 2,
          cols: 2,
          grads: new Float32Array([0.2, 0.1, 0.0, 0.2]),
          updates: new Float32Array([0.25, 0, 0, 0.25]), // CRITICAL update/weight ratio = 0.25
        });

        const jacSpec = diagJacobianExactMatrix([3.0, 0.0, 0.0, 1.0], 2, 2);
        suite.recordJacobian("attn.q_proj", jacSpec, 1);

        const gcPass = diagGradCheckScalar(
          [0.5, -0.3],
          [1.0, -0.6],
          (x) => (x[0] ?? 0) ** 2 + (x[1] ?? 0) ** 2,
          { method: "richardson4th" },
        );
        suite.recordGradCheck("mse_loss_grad", gcPass, 100);

        const adjFail = diagGradCheckAdjoint(
          2,
          2,
          (v) => [2 * (v[0] ?? 0), 3 * (v[1] ?? 0)],
          (u) => [2 * (u[0] ?? 0), -3 * (u[1] ?? 0)], // buggy sign
        );
        suite.recordGradCheck("broken_vjp_adjoint", adjFail, 101);

        assert.equal(suite.hasCritical(), true);

        // 1. Strict RFC 8259 JSON export
        const jsonStr = suite.toJson();
        const parsed = JSON.parse(jsonStr) as {
          step: number;
          model_name: string;
          summary: {
            critical_count: number;
            has_critical: boolean;
            norm_layer_count: number;
            jacobian_layer_count: number;
            grad_check_count: number;
            grad_check_passed_count: number;
          };
          findings: Array<{ severity: string; category: string }>;
        };
        assert.equal(parsed.step, 42);
        assert.equal(parsed.model_name, "synop-tiny-transformer");
        assert.equal(parsed.summary.has_critical, true);
        assert.ok(parsed.summary.critical_count >= 2);
        assert.equal(parsed.summary.norm_layer_count, 2);
        assert.equal(parsed.summary.jacobian_layer_count, 1);
        assert.equal(parsed.summary.grad_check_count, 2);
        assert.equal(parsed.summary.grad_check_passed_count, 1);
        assert.ok(parsed.findings.some((f) => f.category === "update_weight_ratio"));
        assert.ok(parsed.findings.some((f) => f.category === "gradcheck_failed"));

        // 2. GitHub-Flavored Markdown export
        const md = suite.toMarkdown();
        assert.ok(md.includes("# SynOP Diagnostics Report — synop-tiny-transformer (Step 42)"));
        assert.ok(md.includes("## Layer Norms & Update Ratios"));
        assert.ok(md.includes("## Jacobian Spectrum"));
        assert.ok(md.includes("## Gradient Verification (GradCheck)"));
        assert.ok(md.includes("attn.q_proj"));
        assert.ok(md.includes("broken_vjp_adjoint"));

        // 3. Self-contained interactive SVG HTML5 export
        const html = suite.toHtml();
        assert.ok(html.startsWith("<!DOCTYPE html>"));
        assert.ok(html.includes("<svg"));
        assert.ok(html.includes("synop-tiny-transformer"));
        assert.ok(!html.includes("http://") && !html.includes("https://"));
      }

      // 4. Verify TC39 Explicit Resource Management [Symbol.dispose]() ran on scope exit
      assert.ok(suiteRef !== null);
      assert.equal(suiteRef.isDisposed, true);
      // Idempotent second dispose call
      suiteRef[Symbol.dispose]();
      assert.equal(suiteRef.isDisposed, true);
      assert.throws(() => suiteRef?.toJson(), /disposed/i);
    });

    it("reports hasCritical() === false on a healthy suite", () => {
      using suite = new DiagnosticsSuite("healthy-net");
      suite.observeLayer("fc0", new Float32Array([1, 0, 0, 1]), {
        rows: 2,
        cols: 2,
        grads: new Float32Array([0.05, 0, 0, 0.05]),
        updates: new Float32Array([1e-3, 0, 0, 1e-3]),
      });
      suite.recordJacobian("fc0", diagJacobianExactMatrix([1, 0, 0, 1], 2, 2));
      const gc = diagGradCheckScalar([1.0, 2.0], [2.0, 4.0], (x) => (x[0] ?? 0) ** 2 + (x[1] ?? 0) ** 2);
      suite.recordGradCheck("quadratic", gc);

      assert.equal(suite.hasCritical(), false);
      const parsed = JSON.parse(suite.toJson()) as { summary: { has_critical: boolean } };
      assert.equal(parsed.summary.has_critical, false);
    });
  });
});
