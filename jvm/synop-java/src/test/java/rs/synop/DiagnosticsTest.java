package rs.synop;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import rs.synop.diagnostics.AdjointCheckResult;
import rs.synop.diagnostics.Diagnostics.DiagnosticsSuite;
import rs.synop.diagnostics.Diagnostics.GradientChecker;
import rs.synop.diagnostics.Diagnostics.JacobianLens;
import rs.synop.diagnostics.Diagnostics.NormChecker;
import rs.synop.diagnostics.FiniteDiffMethod;
import rs.synop.diagnostics.GradCheckResult;
import rs.synop.diagnostics.JacobianSensitivity;
import rs.synop.diagnostics.JacobianSpectrum;
import rs.synop.diagnostics.LayerHealthMetrics;
import rs.synop.diagnostics.TensorNormMetrics;
import rs.synop.nativeabi.NativeDiagnostics;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

class DiagnosticsTest {

    @Test
    void abiPodLayoutsCallbackDescriptorsAndAll16DowncallsMatchC99Header() {
        // 5/5 POD StructLayouts matching SYNOP_STATIC_ASSERT in synop_c_diagnostics.h
        assertEquals(80L, NativeDiagnostics.JACOBIAN_SPECTRUM_INFO_LAYOUT.byteSize());
        assertEquals(56L, NativeDiagnostics.GRAD_CHECK_INFO_LAYOUT.byteSize());
        assertEquals(48L, NativeDiagnostics.ADJOINT_CHECK_INFO_LAYOUT.byteSize());
        assertEquals(112L, NativeDiagnostics.TENSOR_NORM_INFO_LAYOUT.byteSize());
        assertEquals(64L, NativeDiagnostics.LAYER_HEALTH_INFO_LAYOUT.byteSize());

        // 3/3 Callback FunctionDescriptors
        assertNotNull(NativeDiagnostics.SCALAR_FN);
        assertNotNull(NativeDiagnostics.VEC_FN);
        assertNotNull(NativeDiagnostics.DROP_FN);
        assertEquals(4, NativeDiagnostics.SCALAR_FN.argumentLayouts().size());
        assertEquals(5, NativeDiagnostics.VEC_FN.argumentLayouts().size());
        assertEquals(1, NativeDiagnostics.DROP_FN.argumentLayouts().size());

        // 16/16 C99 ABI MethodHandle downcalls resolved against libsynop_ffi.so
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_JACOBIAN_EXACT_MATRIX);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_JACOBIAN_MATRIX_FREE);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_JACOBIAN_SENSITIVITY);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_GRAD_CHECK_SCALAR);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_GRAD_CHECK_ADJOINT);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_GRAD_CHECK_HESSIAN_SYMMETRY);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_TENSOR_NORMS);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_NEW);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_FREE);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_OBSERVE_LAYER);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_RECORD_JACOBIAN);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_RECORD_GRAD_CHECK);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_EXPORT_JSON);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_EXPORT_MARKDOWN);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_EXPORT_HTML);
        assertNotNull(NativeDiagnostics.SYNOP_DIAG_SUITE_HAS_CRITICAL);
    }

    @Test
    void jacobianExactSvdAndSensitivityMatchAnalyticalValues() {
        // 3x3 diagonal matrix diag(5.0, 2.0, 0.5)
        double[] jac = {
            5.0, 0.0, 0.0,
            0.0, 2.0, 0.0,
            0.0, 0.0, 0.5
        };

        JacobianSpectrum spec = JacobianLens.analyzeExactMatrix(jac, 3, 3).unwrap();
        assertEquals(3L, spec.inDim());
        assertEquals(3L, spec.outDim());
        assertEquals(5.0, spec.sigmaMax(), 1e-9);
        assertEquals(0.5, spec.sigmaMin(), 1e-9);
        assertEquals(10.0, spec.conditionNumber(), 1e-9);
        assertEquals(29.25, spec.frobeniusNormSq(), 1e-9);
        assertEquals(Math.sqrt(29.25), spec.frobeniusNorm(), 1e-9);
        assertEquals(29.25 / 25.0, spec.stableRank(), 1e-9);
        assertTrue(spec.effectiveRank() > 1.0 && spec.effectiveRank() < 3.0);

        double[] svs = spec.singularValues();
        assertEquals(3, svs.length);
        assertEquals(5.0, svs[0], 1e-9);
        assertEquals(2.0, svs[1], 1e-9);
        assertEquals(0.5, svs[2], 1e-9);

        // 2x3 matrix [[3, 0, 4], [0, 5, 0]] -> col L2 = [3, 5, 4], row L2 = [5, 5]
        double[] rect = {
            3.0, 0.0, 4.0,
            0.0, 5.0, 0.0
        };
        JacobianSensitivity sens = JacobianLens.sensitivity(rect, 2, 3).unwrap();
        assertEquals(3, sens.inputSensitivities().length);
        assertEquals(2, sens.outputSensitivities().length);
        assertEquals(3.0, sens.inputSensitivities()[0], 1e-12);
        assertEquals(5.0, sens.inputSensitivities()[1], 1e-12);
        assertEquals(4.0, sens.inputSensitivities()[2], 1e-12);
        assertEquals(5.0, sens.outputSensitivities()[0], 1e-12);
        assertEquals(5.0, sens.outputSensitivities()[1], 1e-12);
    }

    @Test
    void jacobianMatrixFreeUpcallMatchesExactSpectrum() {
        // 3x4 row-major matrix A
        int outDim = 3;
        int inDim = 4;
        double[] a = {
            3.0, 1.0, 0.0, -0.5,
            0.0, 2.5, -1.0, 0.25,
            0.5, 0.0, 1.5, 2.0
        };

        JacobianSpectrum exact = JacobianLens.analyzeExactMatrix(a, outDim, inDim).unwrap();
        JacobianSpectrum mf = JacobianLens.analyzeMatrixFree(
                inDim,
                outDim,
                40,
                3,
                64,
                1337L,
                v -> matVec(a, outDim, inDim, v),
                u -> matTVec(a, outDim, inDim, u)).unwrap();

        assertEquals(inDim, mf.inDim());
        assertEquals(outDim, mf.outDim());
        assertEquals(exact.sigmaMax(), mf.sigmaMax(), 1e-3);
        assertTrue(mf.singularValues().length >= 1);
        assertEquals(exact.singularValues()[0], mf.singularValues()[0], 1e-3);
        assertTrue(mf.frobeniusNorm() > 0.0);
    }

    @Test
    void scalarGradCheckRichardson4thBeatsCentral2ndAndForward1st() {
        // f(x) = sin(x0) + cos(x1) + 0.25 * x2^5 + exp(0.5 * x3)
        double[] x = {0.7, -0.4, 1.1, 0.3};
        double[] analytic = {
            Math.cos(x[0]),
            -Math.sin(x[1]),
            1.25 * Math.pow(x[2], 4),
            0.5 * Math.exp(0.5 * x[3])
        };

        double eps = 1e-2;
        GradCheckResult fwd = GradientChecker.checkScalar(
                x, analytic, FiniteDiffMethod.FORWARD_1ST, eps, 1e-1, 1e-1, DiagnosticsTest::smoothScalar).unwrap();
        GradCheckResult cen = GradientChecker.checkScalar(
                x, analytic, FiniteDiffMethod.CENTRAL_2ND, eps, 1e-3, 1e-3, DiagnosticsTest::smoothScalar).unwrap();
        GradCheckResult rich = GradientChecker.checkScalar(
                x, analytic, FiniteDiffMethod.RICHARDSON_4TH, eps, 1e-7, 1e-7, DiagnosticsTest::smoothScalar).unwrap();

        assertEquals(FiniteDiffMethod.FORWARD_1ST, fwd.method());
        assertEquals(FiniteDiffMethod.CENTRAL_2ND, cen.method());
        assertEquals(FiniteDiffMethod.RICHARDSON_4TH, rich.method());
        assertEquals(4L, rich.numElements());
        assertEquals(0L, rich.nonFiniteCount());
        assertTrue(rich.passed());
        assertTrue(cen.passed());

        // Strict accuracy hierarchy: Richardson 4th << Central 2nd << Forward 1st
        assertTrue(
                rich.maxAbsErr() < cen.maxAbsErr() * 1e-3,
                "Expected Richardson 4th (" + rich.maxAbsErr() + ") << Central 2nd (" + cen.maxAbsErr() + ")");
        assertTrue(
                cen.maxAbsErr() < fwd.maxAbsErr() * 1e-1,
                "Expected Central 2nd (" + cen.maxAbsErr() + ") << Forward 1st (" + fwd.maxAbsErr() + ")");

        // Deliberate bug on index 2 must fail and localize worstIndex == 2
        double[] brokenGrad = analytic.clone();
        brokenGrad[2] += 0.5;
        GradCheckResult failed = GradientChecker.checkScalar(
                x, brokenGrad, FiniteDiffMethod.RICHARDSON_4TH, eps, 1e-5, 1e-6, DiagnosticsTest::smoothScalar)
                .unwrap();
        assertFalse(failed.passed());
        assertEquals(2L, failed.worstIndex());
        assertEquals(0.5, failed.maxAbsErr(), 1e-6);
    }

    @Test
    void adjointCheckPassesConsistentPairAndCatchesSignFlipBug() {
        int outDim = 3;
        int inDim = 4;
        double[] a = {
            1.5, -2.0, 0.5, 1.0,
            0.25, 3.0, -1.5, 0.75,
            -0.5, 1.0, 2.0, -1.25
        };

        AdjointCheckResult ok = GradientChecker.checkAdjoint(
                inDim,
                outDim,
                16,
                1e-9,
                1e-11,
                42L,
                v -> matVec(a, outDim, inDim, v),
                u -> matTVec(a, outDim, inDim, u)).unwrap();
        assertTrue(ok.passed());
        assertEquals(16L, ok.numProbes());
        assertEquals(0L, ok.nonFiniteCount());
        assertTrue(ok.maxAbsErr() < 1e-11, "maxAbsErr=" + ok.maxAbsErr());

        // Sign-flip bug on component 1 of VJP must be caught immediately
        AdjointCheckResult bad = GradientChecker.checkAdjoint(
                inDim,
                outDim,
                16,
                1e-6,
                1e-8,
                42L,
                v -> matVec(a, outDim, inDim, v),
                u -> {
                    double[] g = matTVec(a, outDim, inDim, u);
                    g[1] = -g[1];
                    return g;
                }).unwrap();
        assertFalse(bad.passed());
        assertTrue(bad.maxAbsErr() > 1e-2, "Expected large adjoint mismatch, got " + bad.maxAbsErr());
    }

    @Test
    void hessianSymmetryPassesSymmetricAndRejectsAsymmetric() {
        int dim = 3;
        double[] symH = {
            4.0, 1.5, -0.5,
            1.5, 3.0, 0.75,
            -0.5, 0.75, 2.0
        };
        double[] asymH = {
            4.0, 1.5, -0.5,
            -1.5, 3.0, 0.75,
            -0.5, 0.75, 2.0
        };

        AdjointCheckResult symRes = GradientChecker.checkHessianSymmetry(
                dim, 16, 1e-9, 1e-11, 7L, v -> matVec(symH, dim, dim, v)).unwrap();
        assertTrue(symRes.passed());
        assertEquals(0L, symRes.nonFiniteCount());
        assertTrue(symRes.maxAbsErr() < 1e-11);

        AdjointCheckResult asymRes = GradientChecker.checkHessianSymmetry(
                dim, 16, 1e-6, 1e-8, 7L, v -> matVec(asymH, dim, dim, v)).unwrap();
        assertFalse(asymRes.passed());
        assertTrue(asymRes.maxAbsErr() > 1e-2);
    }

    @Test
    void tensorNormsCompute1DNonFiniteAnd2DSpectralMetrics() {
        // 2x2 diagonal matrix [[3, 0], [0, 1]]: L1=4, L2=sqrt(10), Linf=3, sigma_max=3, stable_rank=10/9
        float[] mat = {3.0f, 0.0f, 0.0f, 1.0f};
        TensorNormMetrics m2d = NormChecker.computeTensorNorms(mat, 2, 2, 40).unwrap();
        assertEquals(4L, m2d.numel());
        assertEquals(0L, m2d.nanCount());
        assertEquals(0L, m2d.posInfCount());
        assertEquals(0L, m2d.negInfCount());
        assertEquals(4.0, m2d.l1Norm(), 1e-5);
        assertEquals(Math.sqrt(10.0), m2d.l2Norm(), 1e-5);
        assertEquals(3.0, m2d.linfNorm(), 1e-5);
        assertEquals(0.5, m2d.zeroFraction(), 1e-6);
        assertTrue(m2d.hasSpectralNorm());
        assertEquals(3.0, m2d.spectralNorm(), 1e-3);
        assertEquals(10.0 / 9.0, m2d.stableRank(), 1e-3);

        // 1D tensor with NaN, +Inf, -Inf
        float[] dirty = {1.0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 0.0f};
        TensorNormMetrics m1d = NormChecker.computeTensorNorms(dirty).unwrap();
        assertEquals(5L, m1d.numel());
        assertEquals(1L, m1d.nanCount());
        assertEquals(1L, m1d.posInfCount());
        assertEquals(1L, m1d.negInfCount());
        assertFalse(m1d.hasSpectralNorm());
        assertEquals(-1.0, m1d.spectralNorm(), 1e-12);
        assertEquals(-1.0, m1d.stableRank(), 1e-12);

        // Mismatched shape rejected
        SynopResult<TensorNormMetrics> badShape = NormChecker.computeTensorNorms(mat, 3, 2, 10);
        assertTrue(badShape.isErr());
        assertEquals(SynopStatus.ERR_INVALID_ARG, badShape.error().status());
    }

    @Test
    void diagnosticsSuiteObservesRecordsExportsJsonMarkdownSvgHtmlAndTracksCritical() {
        try (DiagnosticsSuite suite = DiagnosticsSuite.create("SynopJavaTransformer").unwrap()) {
            assertTrue(suite.isValid());
            assertFalse(suite.hasCritical().unwrap());

            // 1. Observe healthy 2x2 layer with weights, grads, and updates
            float[] weights = {1.0f, 0.2f, -0.3f, 0.9f};
            float[] grads = {0.02f, -0.01f, 0.015f, -0.005f};
            float[] updates = {0.001f, -0.0005f, 0.0008f, -0.0002f};

            LayerHealthMetrics health = suite.observeLayer(
                    1L, 101, "encoder.block0.mlp", weights, 2, 2, grads, updates, 1.0).unwrap();
            assertEquals(101, health.pathId());
            assertTrue(health.weightL2() > 1.0);
            assertTrue(health.gradL2() > 0.0);
            assertTrue(health.updateL2() > 0.0);
            assertTrue(health.updateToWeightRatio() > 0.0);
            assertTrue(health.gradToWeightRatio() > 0.0);
            assertFalse(health.clipSaturated());
            assertFalse(health.hasCritical());

            // 2. Record Jacobian spectrum
            double[] jac = {1.2, 0.0, 0.0, 0.8};
            JacobianSpectrum spec = JacobianLens.analyzeExactMatrix(jac, 2, 2).unwrap();
            suite.recordJacobian(101, "encoder.block0.mlp", spec).unwrap();

            // 3. Record passing gradient check -> still non-critical
            double[] x = {0.5, -0.25};
            double[] g = {Math.cos(x[0]), -Math.sin(x[1])};
            GradCheckResult gcPass = GradientChecker.checkScalar(
                    x, g, FiniteDiffMethod.RICHARDSON_4TH, 1e-3, 1e-6, 1e-6,
                    pt -> Math.sin(pt[0]) + Math.cos(pt[1])).unwrap();
            assertTrue(gcPass.passed());
            suite.recordGradCheck(101, "mlp.grad_ok", gcPass, 1e-6, 1e-6).unwrap();
            assertFalse(suite.hasCritical().unwrap());

            // 4. Export JSON, Markdown, and SVG HTML
            String json = suite.exportJson().unwrap();
            assertTrue(json.trim().startsWith("{") && json.trim().endsWith("}"), "invalid JSON: " + json);
            assertTrue(json.contains("SynopJavaTransformer"));
            assertTrue(json.contains("encoder.block0.mlp"));

            String md = suite.exportMarkdown().unwrap();
            assertTrue(md.contains("SynopJavaTransformer"));
            assertTrue(md.contains("encoder.block0.mlp"));
            assertTrue(md.contains("#"));

            String html = suite.exportHtml().unwrap();
            assertTrue(html.contains("<svg"), "HTML report must embed SVG charts");
            assertTrue(html.contains("SynopJavaTransformer"));
            assertTrue(html.contains("encoder.block0.mlp"));

            // 5. Record failing gradient check -> must trigger critical finding
            double[] wrongG = {Math.cos(x[0]) + 10.0, -Math.sin(x[1])};
            GradCheckResult gcFail = GradientChecker.checkScalar(
                    x, wrongG, FiniteDiffMethod.CENTRAL_2ND, 1e-4, 1e-5, 1e-6,
                    pt -> Math.sin(pt[0]) + Math.cos(pt[1])).unwrap();
            assertFalse(gcFail.passed());
            suite.recordGradCheck(101, "mlp.grad_bug", gcFail, 1e-5, 1e-6).unwrap();
            assertTrue(suite.hasCritical().unwrap());
        }

        // 6. Verify explicit close() invalidates handle and is idempotent
        DiagnosticsSuite manual = DiagnosticsSuite.create("IdempotentClose").unwrap();
        assertTrue(manual.isValid());
        manual.close();
        assertFalse(manual.isValid());
        manual.close();
    }

    private static double smoothScalar(double[] x) {
        return Math.sin(x[0]) + Math.cos(x[1]) + 0.25 * Math.pow(x[2], 5) + Math.exp(0.5 * x[3]);
    }

    private static double[] matVec(double[] a, int outDim, int inDim, double[] v) {
        double[] y = new double[outDim];
        for (int r = 0; r < outDim; r++) {
            double acc = 0.0;
            int base = r * inDim;
            for (int c = 0; c < inDim; c++) {
                acc += a[base + c] * v[c];
            }
            y[r] = acc;
        }
        return y;
    }

    private static double[] matTVec(double[] a, int outDim, int inDim, double[] u) {
        double[] g = new double[inDim];
        for (int r = 0; r < outDim; r++) {
            int base = r * inDim;
            double ur = u[r];
            for (int c = 0; c < inDim; c++) {
                g[c] += a[base + c] * ur;
            }
        }
        return g;
    }
}
