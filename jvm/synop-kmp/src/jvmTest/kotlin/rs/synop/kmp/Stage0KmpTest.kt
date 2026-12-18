package rs.synop.kmp

import kotlin.math.abs
import kotlin.math.exp
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue
import rs.synop.generated.SynopOpSchema

class Stage0KmpTest {

    @Test
    fun ssotSchemaMatchesLiveRustAbiAndOpCount() {
        assertEquals(SynopOpSchema.SCHEMA_ABI_VERSION, SynopRuntime.abiVersion())
        assertEquals(63u, SynopOpSchema.CORE_OP_COUNT)
        assertEquals(SynopOpSchema.CORE_OP_COUNT, SynopRuntime.coreOpCount())
        assertEquals(63, SynopOpSchema.CORE_OPS.size)
        assertTrue(SynopRuntime.version().isNotBlank(), "SynOP version should be non-blank")

        val backends = SynopRuntime.targetBackends()
        assertTrue(backends.isNotEmpty(), "targetBackends() should report at least one backend")
    }

    @Test
    fun inlineValueClassDomainScalarsEnforceRustSafetyContracts() {
        // FiniteF32
        val f32Ok = FiniteF32.tryNew(-42.5f)
        assertTrue(f32Ok.isOk)
        assertEquals(-42.5f, f32Ok.unwrap().value)
        assertEquals(SynopStatus.ERR_NON_FINITE, FiniteF32.tryNew(Float.NaN).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_NON_FINITE, FiniteF32.tryNew(Float.POSITIVE_INFINITY).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_NON_FINITE, FiniteF32.tryNew(Float.NEGATIVE_INFINITY).errorOrNull()?.status)

        // FiniteF64
        val f64Ok = FiniteF64.tryNew(3.141592653589793)
        assertTrue(f64Ok.isOk)
        assertEquals(3.141592653589793, f64Ok.unwrap().value)
        assertEquals(SynopStatus.ERR_NON_FINITE, FiniteF64.tryNew(Double.NaN).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_NON_FINITE, FiniteF64.tryNew(Double.POSITIVE_INFINITY).errorOrNull()?.status)

        // PositiveF32
        val posOk = PositiveF32.tryNew(1e-5f)
        assertTrue(posOk.isOk)
        assertEquals(1e-5f, posOk.unwrap().value)
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, PositiveF32.tryNew(0.0f).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, PositiveF32.tryNew(-0.25f).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_NON_FINITE, PositiveF32.tryNew(Float.NaN).errorOrNull()?.status)

        // NonNegativeF32
        assertEquals(0.0f, NonNegativeF32.tryNew(0.0f).unwrap().value)
        assertEquals(2.5f, NonNegativeF32.tryNew(2.5f).unwrap().value)
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, NonNegativeF32.tryNew(-1e-6f).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_NON_FINITE, NonNegativeF32.tryNew(Float.POSITIVE_INFINITY).errorOrNull()?.status)

        // UnitIntervalF32
        assertEquals(0.0f, UnitIntervalF32.tryNew(0.0f).unwrap().value)
        assertEquals(0.5f, UnitIntervalF32.tryNew(0.5f).unwrap().value)
        assertEquals(1.0f, UnitIntervalF32.tryNew(1.0f).unwrap().value)
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, UnitIntervalF32.tryNew(-0.01f).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, UnitIntervalF32.tryNew(1.01f).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_NON_FINITE, UnitIntervalF32.tryNew(Float.NaN).errorOrNull()?.status)

        // LogProbF32
        assertEquals(0.0f, LogProbF32.tryNew(0.0f).unwrap().value)
        assertEquals(-1.25f, LogProbF32.tryNew(-1.25f).unwrap().value)
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, LogProbF32.tryNew(0.001f).errorOrNull()?.status)
        assertEquals(SynopStatus.ERR_NON_FINITE, LogProbF32.tryNew(Float.NEGATIVE_INFINITY).errorOrNull()?.status)

        // SynopResult.unwrap() throws SynopException on Err & map preserves status
        val errRes = PositiveF32.tryNew(-1.0f)
        assertTrue(errRes.isErr)
        val mappedErr = errRes.map { it.value * 2.0f }
        assertTrue(mappedErr.isErr)
        val thrown = assertFailsWith<SynopException> { mappedErr.unwrap() }
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, thrown.status)
    }

    @Test
    fun deviceAddrRejectsZeroAndAcceptsNonZeroAddresses() {
        val zeroErr = DeviceAddr.tryNew(0uL)
        assertTrue(zeroErr.isErr)
        assertEquals(SynopStatus.ERR_NULL_POINTER, zeroErr.errorOrNull()?.status)

        val lowAddr = DeviceAddr.tryNew(0x1000uL).unwrap()
        assertEquals(0x1000uL, lowAddr.raw)
        assertEquals(0x1000uL, lowAddr.address)

        val highBitAddr = DeviceAddr.tryNew(0xFFFF_0000_0000_2000uL).unwrap()
        assertEquals(0xFFFF_0000_0000_2000uL, highBitAddr.raw)
    }

    @Test
    fun numericStatusClearAndSnapshotReportsCleanLatch() {
        assertTrue(SynopRuntime.numericStatusClear().isOk)
        val snapshot = SynopRuntime.numericStatusSnapshot().unwrap()
        assertTrue(snapshot.isClean, "Latch should be clean after clear()")
        assertEquals(0u, snapshot.rawBits)
        assertFalse(snapshot.hasNan)
        assertFalse(snapshot.hasPosInf)
        assertFalse(snapshot.hasNegInf)
    }

    @Test
    fun typedTensorPhantomTypestateMaskPurificationPipeline() {
        // Reject non-finite data at FiniteState ingress
        val nanReject = TypedTensor.fromF32Finite(
            floatArrayOf(1.0f, Float.NaN, 3.0f, 4.0f),
            longArrayOf(2L, 2L),
        )
        assertEquals(SynopStatus.ERR_NON_FINITE, nanReject.errorOrNull()?.status)

        // MaskSafeState accepts -Inf, rejects +Inf and NaN
        val maskSafePosInf = TypedTensor.fromF32MaskSafe(
            floatArrayOf(0.0f, Float.POSITIVE_INFINITY),
            longArrayOf(2L),
        )
        assertEquals(SynopStatus.ERR_NON_FINITE, maskSafePosInf.errorOrNull()?.status)

        TypedTensor.fromF32MaskSafe(
            floatArrayOf(0.0f, Float.NEGATIVE_INFINITY),
            longArrayOf(2L),
        ).unwrap().use { okMaskSafe ->
            assertEquals(2L, okMaskSafe.numel())
        }

        // Full compile-time state transition:
        // TypedTensor<FiniteState> + TypedTensor<MaskSafeState> -> TypedTensor<MaskSafeState>
        // -> softmaxMaskSafe() -> TypedTensor<FiniteState>
        // -> logSoftmaxMaskSafe() -> TypedTensor<MaskSafeState>
        val scoresData = floatArrayOf(
            1.0f, 2.0f, 3.0f,
            0.5f, 1.5f, -0.5f,
            -1.0f, 0.0f, 1.0f,
        )
        TypedTensor.fromF32Finite(scoresData, longArrayOf(3L, 3L)).unwrap().use { scores: TypedTensor<FiniteState> ->
            assertEquals(2, scores.rank())
            assertEquals(9L, scores.numel())
            assertContentEquals(longArrayOf(3L, 3L), scores.shape())

            TypedTensor.causalMaskF32(3L).unwrap().use { mask: TypedTensor<MaskSafeState> ->
                scores.applyAdditiveMask(mask).unwrap().use { masked: TypedTensor<MaskSafeState> ->
                    val maskedVals = masked.toFloatArray()
                    assertEquals(Float.NEGATIVE_INFINITY, maskedVals[1])
                    assertEquals(Float.NEGATIVE_INFINITY, maskedVals[2])
                    assertEquals(Float.NEGATIVE_INFINITY, maskedVals[5])

                    masked.softmaxMaskSafe().unwrap().use { probs: TypedTensor<FiniteState> ->
                        val p = probs.toFloatArray()
                        assertTrue(p.all { it.isFinite() }, "softmaxMaskSafe must purify all -Inf entries")
                        // Upper triangle strictly zero
                        assertEquals(0.0f, p[1], 1e-7f)
                        assertEquals(0.0f, p[2], 1e-7f)
                        assertEquals(0.0f, p[5], 1e-7f)
                        // Row 0 has single unmasked element -> probability 1.0
                        assertEquals(1.0f, p[0], 1e-6f)
                        // Every row sums to 1.0
                        for (row in 0 until 3) {
                            val rowSum = p[row * 3] + p[row * 3 + 1] + p[row * 3 + 2]
                            assertEquals(1.0f, rowSum, 1e-5f, "row $row should sum to 1.0")
                        }
                    }

                    masked.logSoftmaxMaskSafe().unwrap().use { logProbs: TypedTensor<MaskSafeState> ->
                        val lp = logProbs.toFloatArray()
                        assertEquals(Float.NEGATIVE_INFINITY, lp[1])
                        assertEquals(Float.NEGATIVE_INFINITY, lp[2])
                        assertEquals(Float.NEGATIVE_INFINITY, lp[5])
                        assertEquals(0.0f, lp[0], 1e-6f)
                        for (row in 0 until 3) {
                            var expSum = 0.0
                            for (col in 0 until 3) {
                                val v = lp[row * 3 + col]
                                if (col <= row) {
                                    assertTrue(v.isFinite() && v <= 1e-6f)
                                    expSum += exp(v.toDouble())
                                }
                            }
                            assertEquals(1.0, expSum, 1e-5, "exp(logSoftmax) row $row should sum to 1.0")
                        }
                    }
                }
            }
        }
    }

    @Test
    fun finiteAddZerosOnesAndMatmulWorkLive() {
        TypedTensor.zerosF32(longArrayOf(2L, 3L)).unwrap().use { z ->
            TypedTensor.onesF32(longArrayOf(2L, 3L)).unwrap().use { o ->
                z.addFinite(o).unwrap().use { sum ->
                    assertContentEquals(longArrayOf(2L, 3L), sum.shape())
                    val arr = sum.toFloatArray()
                    assertEquals(6, arr.size)
                    assertTrue(arr.all { abs(it - 1.0f) < 1e-6f })
                }
            }
        }

        // A [2x3] @ B [3x2] = C [2x2]
        val aData = floatArrayOf(1f, 2f, 3f, 4f, 5f, 6f)
        val bData = floatArrayOf(7f, 8f, 9f, 10f, 11f, 12f)
        TypedTensor.fromF32Finite(aData, longArrayOf(2L, 3L)).unwrap().use { a ->
            TypedTensor.fromF32Finite(bData, longArrayOf(3L, 2L)).unwrap().use { b ->
                a.matmul(b, transposeB = false).unwrap().use { c ->
                    assertContentEquals(longArrayOf(2L, 2L), c.shape())
                    val out = c.toFloatArray()
                    assertEquals(58f, out[0], 1e-4f)
                    assertEquals(64f, out[1], 1e-4f)
                    assertEquals(139f, out[2], 1e-4f)
                    assertEquals(154f, out[3], 1e-4f)
                }
            }

            // A [2x3] @ B^T where B is [2x3] -> [2x2]
            TypedTensor.fromF32Finite(aData, longArrayOf(2L, 3L)).unwrap().use { bt ->
                a.matmul(bt, transposeB = true).unwrap().use { gram ->
                    assertContentEquals(longArrayOf(2L, 2L), gram.shape())
                    val out = gram.toFloatArray()
                    assertEquals(14f, out[0], 1e-4f)
                    assertEquals(32f, out[1], 1e-4f)
                    assertEquals(32f, out[2], 1e-4f)
                    assertEquals(77f, out[3], 1e-4f)
                }
            }
        }
    }

    @Test
    fun rlGrpoLossAndOpdDivergenceLossWorkLive() {
        val policy = floatArrayOf(-0.5f, -1.2f, -0.3f, -2.0f)
        val old = floatArrayOf(-0.6f, -1.0f, -0.35f, -1.9f)
        val ref = floatArrayOf(-0.55f, -1.1f, -0.4f, -1.8f)
        val adv = floatArrayOf(1.0f, -0.5f, 0.75f, -1.25f)

        val grpo = SynopRuntime.grpoLoss(policy, old, ref, adv).unwrap()
        assertTrue(grpo.totalLoss.isFinite())
        assertTrue(grpo.policyLoss.isFinite())
        assertTrue(grpo.klLoss.isFinite())
        assertTrue(grpo.clipFraction in 0.0..1.0)
        assertTrue(grpo.approxKl.isFinite())

        val grpoNoRef = SynopRuntime.grpoLoss(policy, old, null, adv, klBeta = 0.0).unwrap()
        assertTrue(grpoNoRef.totalLoss.isFinite())
        assertEquals(0.0, grpoNoRef.klLoss, 1e-9)

        val grpoNan = SynopRuntime.grpoLoss(floatArrayOf(Float.NaN), floatArrayOf(-0.5f), null, floatArrayOf(1.0f))
        assertTrue(grpoNan.isErr)
        assertNotNull(grpoNan.errorOrNull())

        // OPD divergence: identical student == teacher yields ~0.0 across all 3 modes
        for (mode in OpdMode.entries) {
            val zeroDiv = SynopRuntime.opdDivergenceLoss(policy, policy, mode).unwrap()
            assertEquals(0.0, zeroDiv, 1e-6, "Identical distributions should have 0 divergence for $mode")

            val nonZeroDiv = SynopRuntime.opdDivergenceLoss(policy, ref, mode).unwrap()
            assertTrue(nonZeroDiv.isFinite(), "OPD divergence should be finite for $mode")
        }

        val opdNan = SynopRuntime.opdDivergenceLoss(floatArrayOf(Float.NaN), floatArrayOf(-0.5f))
        assertTrue(opdNan.isErr)
    }
}
