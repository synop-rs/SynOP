package rs.synop.kmp

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class DiagnosticsKmpTest {

    @Test
    fun analyzeJacobianExactMatrixComputesExactSpectrumAndRejectsInvalidShape() {
        val jac = doubleArrayOf(
            4.0, 0.0, 0.0,
            0.0, 2.0, 0.0,
            0.0, 0.0, 1.0,
        )
        val spec = SynopDiagnostics.analyzeJacobianExactMatrix(jac, outDim = 3, inDim = 3).unwrap()
        assertEquals(3L, spec.inDim)
        assertEquals(3L, spec.outDim)
        assertTrue(abs(spec.sigmaMax - 4.0) < 1e-9)
        assertTrue(abs(spec.sigmaMin - 1.0) < 1e-9)
        assertTrue(abs(spec.conditionNumber - 4.0) < 1e-9)
        assertTrue(abs(spec.frobeniusNormSq - 21.0) < 1e-9)
        assertTrue(abs(spec.frobeniusNorm - sqrt(21.0)) < 1e-9)
        assertEquals(3, spec.singularValues.size)
        assertTrue(abs(spec.singularValues[0] - 4.0) < 1e-9)
        assertTrue(abs(spec.singularValues[1] - 2.0) < 1e-9)
        assertTrue(abs(spec.singularValues[2] - 1.0) < 1e-9)

        val bad = SynopDiagnostics.analyzeJacobianExactMatrix(jac, outDim = 2, inDim = 3)
        assertTrue(bad.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, bad.errorOrNull()?.status)
    }

    @Test
    fun checkScalarGradRichardson4thBeatsCentral2ndAndDetectsBug() {
        val x = doubleArrayOf(0.6, -0.5, 1.2)
        val analytic = doubleArrayOf(
            cos(x[0]),
            -sin(x[1]),
            1.25 * x[2].pow(4),
        )
        val f: (DoubleArray) -> Double = { pt ->
            sin(pt[0]) + cos(pt[1]) + 0.25 * pt[2].pow(5)
        }

        val cen = SynopDiagnostics.checkScalarGrad(
            x = x,
            analyticGrad = analytic,
            method = FiniteDiffMethodKmp.CENTRAL_2ND,
            eps = 1e-2,
            rtol = 1e-3,
            atol = 1e-3,
            f = f,
        ).unwrap()
        val rich = SynopDiagnostics.checkScalarGrad(
            x = x,
            analyticGrad = analytic,
            method = FiniteDiffMethodKmp.RICHARDSON_4TH,
            eps = 1e-2,
            rtol = 1e-7,
            atol = 1e-7,
            f = f,
        ).unwrap()

        assertTrue(cen.passed)
        assertTrue(rich.passed)
        assertEquals(FiniteDiffMethodKmp.RICHARDSON_4TH, rich.method)
        assertTrue(
            rich.maxAbsErr < cen.maxAbsErr * 1e-3,
            "Richardson 4th (${rich.maxAbsErr}) should strictly beat Central 2nd (${cen.maxAbsErr})",
        )

        val wrong = doubleArrayOf(analytic[0], analytic[1] + 0.25, analytic[2])
        val failed = SynopDiagnostics.checkScalarGrad(
            x = x,
            analyticGrad = wrong,
            method = FiniteDiffMethodKmp.RICHARDSON_4TH,
            eps = 1e-2,
            rtol = 1e-5,
            atol = 1e-6,
            f = f,
        ).unwrap()
        assertFalse(failed.passed)
        assertEquals(1L, failed.worstIndex)
    }

    @Test
    fun computeTensorNormsComputes1DAnd2DSpectralNorms() {
        val mat = floatArrayOf(3.0f, 0.0f, 0.0f, 1.0f)
        val m2d = SynopDiagnostics.computeTensorNorms(mat, rows = 2, cols = 2, powerIters = 40).unwrap()
        assertEquals(4L, m2d.numel)
        assertEquals(0L, m2d.nanCount)
        assertTrue(abs(m2d.l1Norm - 4.0) < 1e-5)
        assertTrue(abs(m2d.l2Norm - sqrt(10.0)) < 1e-5)
        assertTrue(abs(m2d.linfNorm - 3.0) < 1e-5)
        assertTrue(m2d.hasSpectralNorm)
        assertTrue(abs(m2d.spectralNorm - 3.0) < 1e-3)
        assertTrue(abs(m2d.stableRank - (10.0 / 9.0)) < 1e-3)

        val m1d = SynopDiagnostics.computeTensorNorms(floatArrayOf(1.0f, Float.NaN, 0.0f)).unwrap()
        assertEquals(3L, m1d.numel)
        assertEquals(1L, m1d.nanCount)
        assertFalse(m1d.hasSpectralNorm)
    }
}
