package rs.synop.kmp

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class Stage2KmpTest {

    @Test
    fun computeRmsNormSiluGeluMatchMathematicalReferencesLive() {
        val xVals = floatArrayOf(1.0f, -1.0f, 2.0f, 0.0f)
        val wVals = floatArrayOf(1.0f, 1.0f, 1.0f, 1.0f)

        SynopTensor.fromF32Finite(xVals, longArrayOf(1L, 4L)).unwrap().use { x ->
            SynopTensor.fromF32Finite(wVals, longArrayOf(4L)).unwrap().use { w ->
                // RMSNorm: rms = sqrt((1 + 1 + 4 + 0) / 4 + 1e-6) = sqrt(1.5 + 1e-6)
                SynopCompute.rmsNorm(x, w, eps = 1e-6f).unwrap().use { rms ->
                    val out = rms.toFloatArray()
                    assertEquals(4, out.size)
                    val invRms = (1.0 / sqrt(1.5 + 1e-6)).toFloat()
                    assertTrue(abs(out[0] - 1.0f * invRms) < 1e-4f, "rmsNorm[0]=${out[0]}")
                    assertTrue(abs(out[1] - (-1.0f * invRms)) < 1e-4f, "rmsNorm[1]=${out[1]}")
                    assertTrue(abs(out[2] - 2.0f * invRms) < 1e-4f, "rmsNorm[2]=${out[2]}")
                    assertTrue(abs(out[3]) < 1e-5f, "rmsNorm[3]=${out[3]}")
                }

                // SiLU: x * sigmoid(x)
                SynopCompute.silu(x).unwrap().use { silu ->
                    val out = silu.toFloatArray()
                    assertEquals(4, out.size)
                    val expected0 = (1.0 / (1.0 + exp(-1.0))).toFloat()
                    assertTrue(abs(out[0] - expected0) < 1e-4f, "silu[0]=${out[0]}")
                    assertTrue(abs(out[3]) < 1e-5f, "silu[3]=${out[3]}")
                }

                // GELU: gelu(1.0) ~= 0.8413, gelu(0.0) == 0.0
                SynopCompute.gelu(x).unwrap().use { gelu ->
                    val out = gelu.toFloatArray()
                    assertEquals(4, out.size)
                    assertTrue(out[0] > 0.8f && out[0] < 0.86f, "gelu[0]=${out[0]}")
                    assertTrue(abs(out[3]) < 1e-5f, "gelu[3]=${out[3]}")
                }
            }
        }
    }

    @Test
    fun computeFlashAttnResolveVersionCoversSm90Sm100ExplicitAndRejectsNegative() {
        val fa90Auto = SynopCompute.flashAttnResolveVersion(9, 0).unwrap()
        assertTrue(fa90Auto.isNotBlank(), "SM 9.0 auto FlashAttention version must be non-blank")

        val fa90Explicit = SynopCompute.flashAttnResolveVersion(9, 0, "fa3").unwrap()
        assertTrue(fa90Explicit.isNotBlank(), "SM 9.0 explicit fa3 version must be non-blank")

        val fa100Auto = SynopCompute.flashAttnResolveVersion(10, 0).unwrap()
        assertTrue(fa100Auto.isNotBlank(), "SM 10.0 auto FlashAttention version must be non-blank")

        val bad = SynopCompute.flashAttnResolveVersion(-1, 0)
        assertTrue(bad.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, bad.errorOrNull()?.status)
    }

    @Test
    fun linalgCholeskySolveAndSlogdetMatchExactSpdMatrixLive() {
        // SPD 2x2: A = [[4, 2], [2, 3]], det(A) = 8; b = [[8], [7]] -> x = [[1.25], [1.5]]
        val aData = floatArrayOf(4.0f, 2.0f, 2.0f, 3.0f)
        val bData = floatArrayOf(8.0f, 7.0f)

        SynopTensor.fromF32Finite(aData, longArrayOf(2L, 2L)).unwrap().use { a ->
            SynopTensor.fromF32Finite(bData, longArrayOf(2L, 1L)).unwrap().use { b ->
                SynopLinalg.cholesky(a).unwrap().use { chol ->
                    val l = chol.toFloatArray()
                    assertEquals(4, l.size)
                    assertTrue(abs(l[0] - 2.0f) < 1e-4f, "L[0,0]=${l[0]}")
                    assertTrue(abs(l[1] - 0.0f) < 1e-4f, "L[0,1]=${l[1]}")
                    assertTrue(abs(l[2] - 1.0f) < 1e-4f, "L[1,0]=${l[2]}")
                    assertTrue(abs(l[3] - sqrt(2.0).toFloat()) < 1e-4f, "L[1,1]=${l[3]}")
                }

                SynopLinalg.solve(a, b).unwrap().use { x ->
                    val sol = x.toFloatArray()
                    assertEquals(2, sol.size)
                    assertTrue(abs(sol[0] - 1.25f) < 1e-4f, "x[0]=${sol[0]}")
                    assertTrue(abs(sol[1] - 1.5f) < 1e-4f, "x[1]=${sol[1]}")
                }

                val sd = SynopLinalg.slogdet(a).unwrap()
                assertTrue(abs(sd.sign - 1.0) < 1e-6, "sign=${sd.sign}")
                assertTrue(abs(sd.logabsdet - ln(8.0)) < 1e-4, "logabsdet=${sd.logabsdet}")
            }
        }
    }

    @Test
    fun ioSafetensorsRoundtripPreservesExactShapeAndValuesLive() {
        val originalData = floatArrayOf(4.0f, 2.0f, -1.5f, 3.25f)
        val dims = longArrayOf(2L, 2L)

        SynopTensor.fromF32Finite(originalData, dims).unwrap().use { original ->
            SynopIo.safetensorsRoundtrip("mobile.layer1.weight", original).unwrap().use { reloaded ->
                assertEquals(2, reloaded.rank())
                assertEquals(4L, reloaded.numel())
                assertTrue(dims.contentEquals(reloaded.shape()), "reloaded shape must match [2, 2]")
                val values = reloaded.toFloatArray()
                assertEquals(originalData.size, values.size)
                for (i in originalData.indices) {
                    assertTrue(
                        abs(values[i] - originalData[i]) < 1e-6f,
                        "mismatch at $i: expected ${originalData[i]}, got ${values[i]}",
                    )
                }
            }
        }
    }

    @Test
    fun layer1And2CatalogCountsArePositiveAndMatchLiveRustFfi() {
        val counts = SynopLayer1And2Catalog.catalogCounts().unwrap()
        assertTrue(counts.computeSymbolCount > 0, "computeSymbolCount=${counts.computeSymbolCount}")
        assertTrue(counts.distSymbolCount > 0, "distSymbolCount=${counts.distSymbolCount}")
        assertTrue(counts.graphSymbolCount > 0, "graphSymbolCount=${counts.graphSymbolCount}")
        assertTrue(counts.tensorSymbolCount > 0, "tensorSymbolCount=${counts.tensorSymbolCount}")
        assertTrue(counts.ioSymbolCount > 0, "ioSymbolCount=${counts.ioSymbolCount}")

        assertEquals(331, counts.computeSymbolCount)
        assertEquals(53, counts.distSymbolCount)
        assertEquals(59, counts.graphSymbolCount)
        assertEquals(45, counts.tensorSymbolCount)
        assertEquals(29, counts.ioSymbolCount)
    }
}
