package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;
import rs.synop.SynopRuntime.OpdMode;
import rs.synop.core.Tensor;
import rs.synop.core.TypedTensor;
import rs.synop.core.TypedTensor.FiniteState;
import rs.synop.core.TypedTensor.MaskSafeState;
import rs.synop.core.TypedTensor.UnverifiedState;
import rs.synop.generated.SynopOpSchema;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.DomainScalars.DeviceAddr;
import rs.synop.safety.DomainScalars.FiniteF32;
import rs.synop.safety.DomainScalars.FiniteF64;
import rs.synop.safety.DomainScalars.GrpoLossResult;
import rs.synop.safety.DomainScalars.LogProbF32;
import rs.synop.safety.DomainScalars.NonNegativeF32;
import rs.synop.safety.DomainScalars.NumericStatusInfo;
import rs.synop.safety.DomainScalars.PositiveF32;
import rs.synop.safety.DomainScalars.UnitIntervalF32;
import rs.synop.safety.SynopError;
import rs.synop.safety.SynopException;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

final class Stage0SmokeTest {

    @Test
    void ssotMetadataAndPodStructLayoutsMatchRustAbi() {
        String version = SynopRuntime.version();
        assertFalse(version.isBlank(), "SynOP version must be non-empty");
        assertEquals(SynopOpSchema.SCHEMA_ABI_VERSION, SynopRuntime.abiVersion());
        assertEquals(SynopOpSchema.CORE_OP_COUNT, SynopRuntime.coreOpCount());
        assertEquals(63, SynopRuntime.coreOpCount());
        assertEquals(63, SynopOpSchema.CORE_OPS.size());

        List<String> backends = SynopRuntime.targetBackends().unwrap();
        assertFalse(backends.isEmpty(), "targetBackends must be non-empty");
        assertTrue(backends.contains("cpu"));
        assertTrue(backends.contains("cuda"));

        assertEquals(12L, NativeCore.NUMERIC_STATUS_INFO_LAYOUT.byteSize());
        assertEquals(40L, NativeCore.GRPO_LOSS_RESULT_LAYOUT.byteSize());
    }

    @Test
    void domainScalarsDeviceAddrAndSliceValidatorsViaLiveRustFfi() {
        // FiniteF32
        assertEquals(-2.5f, FiniteF32.tryNew(-2.5f).unwrap().value(), 1e-6f);
        SynopResult<FiniteF32> nanF32 = FiniteF32.tryNew(Float.NaN);
        assertTrue(nanF32.isErr());
        assertEquals(SynopStatus.ERR_NON_FINITE, nanF32.error().status());
        assertEquals(SynopStatus.ERR_NON_FINITE, SynopRuntime.lastErrorCode());
        assertFalse(SynopRuntime.lastError().message().isBlank());
        assertTrue(FiniteF32.tryNew(Float.POSITIVE_INFINITY).isErr());
        assertTrue(FiniteF32.tryNew(Float.NEGATIVE_INFINITY).isErr());

        SynopRuntime.clearLastError();
        assertEquals(SynopStatus.OK, SynopRuntime.lastErrorCode());

        // FiniteF64
        assertEquals(3.141592653589793, FiniteF64.tryNew(3.141592653589793).unwrap().value(), 1e-12);
        assertEquals(SynopStatus.ERR_NON_FINITE, FiniteF64.tryNew(Double.POSITIVE_INFINITY).error().status());
        assertEquals(SynopStatus.ERR_NON_FINITE, FiniteF64.tryNew(Double.NaN).error().status());

        // PositiveF32
        assertEquals(1e-3f, PositiveF32.tryNew(1e-3f).unwrap().value(), 1e-6f);
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, PositiveF32.tryNew(0.0f).error().status());
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, PositiveF32.tryNew(-1.0f).error().status());
        assertEquals(SynopStatus.ERR_NON_FINITE, PositiveF32.tryNew(Float.POSITIVE_INFINITY).error().status());

        // NonNegativeF32
        assertEquals(0.0f, NonNegativeF32.tryNew(0.0f).unwrap().value(), 1e-6f);
        assertEquals(2.5f, NonNegativeF32.tryNew(2.5f).unwrap().value(), 1e-6f);
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, NonNegativeF32.tryNew(-0.1f).error().status());
        assertEquals(SynopStatus.ERR_NON_FINITE, NonNegativeF32.tryNew(Float.NaN).error().status());

        // UnitIntervalF32
        assertEquals(0.0f, UnitIntervalF32.tryNew(0.0f).unwrap().value(), 1e-6f);
        assertEquals(0.5f, UnitIntervalF32.tryNew(0.5f).unwrap().value(), 1e-6f);
        assertEquals(1.0f, UnitIntervalF32.tryNew(1.0f).unwrap().value(), 1e-6f);
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, UnitIntervalF32.tryNew(-0.01f).error().status());
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, UnitIntervalF32.tryNew(1.01f).error().status());
        assertEquals(SynopStatus.ERR_NON_FINITE, UnitIntervalF32.tryNew(Float.NaN).error().status());

        // LogProbF32
        assertEquals(0.0f, LogProbF32.tryNew(0.0f).unwrap().value(), 1e-6f);
        assertEquals(-0.25f, LogProbF32.tryNew(-0.25f).unwrap().value(), 1e-6f);
        assertEquals(SynopStatus.ERR_OUT_OF_DOMAIN, LogProbF32.tryNew(0.1f).error().status());
        assertEquals(SynopStatus.ERR_NON_FINITE, LogProbF32.tryNew(Float.NEGATIVE_INFINITY).error().status());

        // DeviceAddr
        assertEquals(0x1000L, DeviceAddr.tryNew(0x1000L).unwrap().address());
        SynopResult<DeviceAddr> zeroAddr = DeviceAddr.tryNew(0L);
        assertTrue(zeroAddr.isErr());
        assertEquals(SynopStatus.ERR_NULL_POINTER, zeroAddr.error().status());

        // Slice validators
        assertTrue(SynopRuntime.validateF32Slice(new float[] {1.0f, -2.0f, 3.5f}).isOk());
        long[] badF32Idx = new long[1];
        SynopResult<Void> badF32 = SynopRuntime.validateF32Slice(
                new float[] {1.0f, 2.0f, Float.NaN}, badF32Idx);
        assertTrue(badF32.isErr());
        assertEquals(SynopStatus.ERR_NON_FINITE, badF32.error().status());
        assertEquals(2L, badF32Idx[0]);

        assertTrue(SynopRuntime.validateF64Slice(new double[] {1.0, -2.0}).isOk());
        long[] badF64Idx = new long[1];
        SynopResult<Void> badF64 = SynopRuntime.validateF64Slice(
                new double[] {1.0, Double.NEGATIVE_INFINITY}, badF64Idx);
        assertTrue(badF64.isErr());
        assertEquals(SynopStatus.ERR_NON_FINITE, badF64.error().status());
        assertEquals(1L, badF64Idx[0]);
    }

    @Test
    void deviceNumericStatusClearAndSnapshot() {
        assertTrue(SynopRuntime.numericStatusClear().isOk());
        NumericStatusInfo snap = SynopRuntime.numericStatusSnapshot().unwrap();
        assertTrue(snap.isClean());
        assertFalse(snap.hasNan());
        assertFalse(snap.hasPosInf());
        assertFalse(snap.hasNegInf());
        assertEquals(0, snap.rawBits());
    }

    @Test
    void tensorLifecycleCoreOpsAndTypedTensorPhantomTypestate() {
        long[] dims2x2 = {2L, 2L};
        try (Tensor a = Tensor.fromF32Finite(new float[] {1f, 2f, 3f, 4f}, dims2x2).unwrap();
             Tensor b = Tensor.fromF32Finite(new float[] {5f, 6f, 7f, 8f}, dims2x2).unwrap();
             Tensor sum = a.add(b).unwrap();
             Tensor diff = b.sub(a).unwrap();
             Tensor prod = a.mul(b).unwrap();
             Tensor mm = a.matmul(b).unwrap();
             Tensor cloned = a.cloneTensor().unwrap();
             Tensor zeros = Tensor.zerosF32(dims2x2).unwrap();
             Tensor ones = Tensor.onesF32(dims2x2).unwrap();
             Tensor sm = a.softmax().unwrap()) {

            assertEquals(2L, a.rank().unwrap());
            assertEquals(4L, a.numel().unwrap());
            assertArrayEquals(dims2x2, a.shape().unwrap());
            assertTrue(a.assertFinite().isOk());
            assertTrue(a.assertMaskSafe().isOk());

            assertArrayEquals(new float[] {6f, 8f, 10f, 12f}, sum.toF32Array().unwrap(), 1e-4f);
            assertArrayEquals(new float[] {4f, 4f, 4f, 4f}, diff.toF32Array().unwrap(), 1e-4f);
            assertArrayEquals(new float[] {5f, 12f, 21f, 32f}, prod.toF32Array().unwrap(), 1e-4f);
            assertArrayEquals(new float[] {19f, 22f, 43f, 50f}, mm.toF32Array().unwrap(), 1e-4f);
            assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, cloned.toF32Array().unwrap(), 1e-4f);
            assertArrayEquals(new float[] {0f, 0f, 0f, 0f}, zeros.toF32Array().unwrap(), 1e-6f);
            assertArrayEquals(new float[] {1f, 1f, 1f, 1f}, ones.toF32Array().unwrap(), 1e-6f);

            float[] smVals = sm.toF32Array().unwrap();
            assertEquals(1.0f, smVals[0] + smVals[1], 1e-4f);
            assertEquals(1.0f, smVals[2] + smVals[3], 1e-4f);
        }

        // F64 & I64 round-trips + dtypeTag
        long[] vec2 = {2L};
        try (Tensor tF64 = Tensor.fromF64(new double[] {1.5, -2.5}, vec2).unwrap();
             Tensor tI64 = Tensor.fromI64(new long[] {11L, -22L}, vec2).unwrap()) {
            assertEquals(20, tF64.dtypeTag().unwrap());
            assertArrayEquals(new double[] {1.5, -2.5}, tF64.toF64Array().unwrap(), 1e-12);
            assertEquals(9, tI64.dtypeTag().unwrap());
            assertArrayEquals(new long[] {11L, -22L}, tI64.toI64Array().unwrap());
        }

        // Compile-time phantom typestate pipeline:
        // TypedTensor<FiniteState> + TypedTensor<MaskSafeState> -> TypedTensor<MaskSafeState>
        //   -> softmaxMaskSafe() -> TypedTensor<FiniteState>
        //   -> logSoftmaxMaskSafe() -> TypedTensor<MaskSafeState>
        try (TypedTensor<FiniteState> tScores =
                     TypedTensor.fromF32Finite(new float[] {1f, 2f, 0.5f, 1.5f}, dims2x2).unwrap();
             TypedTensor<FiniteState> tBias =
                     TypedTensor.fromF32Finite(new float[] {0f, 0f, 0f, 0f}, dims2x2).unwrap();
             TypedTensor<FiniteState> tScoresPlus = TypedTensor.addFinite(tScores, tBias).unwrap();
             TypedTensor<MaskSafeState> tMask = TypedTensor.causalMaskF32(2L).unwrap();
             TypedTensor<MaskSafeState> tMasked =
                     TypedTensor.applyAdditiveMask(tScoresPlus, tMask).unwrap();
             TypedTensor<FiniteState> tProbs = TypedTensor.softmaxMaskSafe(tMasked).unwrap();
             TypedTensor<MaskSafeState> tLogProbs = TypedTensor.logSoftmaxMaskSafe(tMasked).unwrap()) {

            float[] probs = tProbs.asTensor().toF32Array().unwrap();
            assertEquals(1.0f, probs[0], 1e-4f);
            assertEquals(0.0f, probs[1], 1e-4f);
            assertEquals(1.0f, probs[2] + probs[3], 1e-4f);
            assertTrue(tProbs.asTensor().assertFinite().isOk());

            assertTrue(tLogProbs.isValid());
            assertTrue(tLogProbs.asTensor().assertMaskSafe().isOk());
            float[] logProbs = tLogProbs.asTensor().toF32Array().unwrap();
            assertEquals(0.0f, logProbs[0], 1e-4f);
            assertEquals(Float.NEGATIVE_INFINITY, logProbs[1]);
        }

        // Unverified -> FiniteState / MaskSafeState promotion
        try (TypedTensor<UnverifiedState> rawFin = TypedTensor.fromUnverified(
                Tensor.fromF32(new float[] {1f, 2f}, vec2).unwrap());
             TypedTensor<FiniteState> verifiedFin = TypedTensor.verifyFinite(rawFin).unwrap()) {
            assertFalse(rawFin.isValid(), "ownership moved into FiniteState");
            assertTrue(verifiedFin.isValid());
        }

        try (TypedTensor<UnverifiedState> rawMask = TypedTensor.fromUnverified(
                Tensor.fromF32(new float[] {0f, Float.NEGATIVE_INFINITY}, vec2).unwrap());
             TypedTensor<MaskSafeState> verifiedMask = TypedTensor.verifyMaskSafe(rawMask).unwrap()) {
            assertFalse(rawMask.isValid(), "ownership moved into MaskSafeState");
            assertTrue(verifiedMask.isValid());
        }
    }

    @Test
    void clipAndVerifyGradsClipsCleanlyAndRejectsNanPoison() {
        long[] vec2 = {2L};
        PositiveF32 maxNorm = PositiveF32.tryNew(2.5f).unwrap();

        try (Tensor cleanGrad = Tensor.fromF32Finite(new float[] {3f, 4f}, vec2).unwrap()) {
            float totalNorm = Tensor.clipAndVerifyGrads(List.of(cleanGrad), maxNorm).unwrap();
            assertEquals(2.5f, totalNorm, 1e-3f);
        }

        try (Tensor poisonedGrad = Tensor.fromF32(new float[] {1f, Float.NaN}, vec2).unwrap()) {
            SynopResult<Float> res = Tensor.clipAndVerifyGrads(List.of(poisonedGrad), maxNorm);
            assertTrue(res.isErr(), "NaN-poisoned gradient must be rejected");
            assertEquals(SynopStatus.ERR_NON_FINITE, res.error().status());
        }
    }

    @Test
    void rlGrpoAndOpdDivergenceReturnFiniteMetrics() {
        float[] pol = {-1.0f, -0.8f};
        float[] old = {-1.1f, -0.9f};
        float[] refp = {-1.05f, -0.85f};
        float[] adv = {1.0f, -0.5f};

        GrpoLossResult grpo = SynopRuntime.grpoLoss(pol, old, refp, adv).unwrap();
        assertTrue(Double.isFinite(grpo.totalLoss()));
        assertTrue(Double.isFinite(grpo.policyLoss()));
        assertTrue(Double.isFinite(grpo.klLoss()));
        assertTrue(Double.isFinite(grpo.clipFraction()));
        assertTrue(Double.isFinite(grpo.approxKl()));

        GrpoLossResult grpoNoRef = SynopRuntime.grpoLoss(pol, old, null, adv, 0.2, 0.2, 0.0).unwrap();
        assertTrue(Double.isFinite(grpoNoRef.totalLoss()));
        assertEquals(0.0, grpoNoRef.klLoss(), 1e-9);

        for (OpdMode mode : OpdMode.values()) {
            double loss = SynopRuntime.opdDivergenceLoss(pol, refp, mode).unwrap();
            assertTrue(Double.isFinite(loss), "OPD loss must be finite for mode " + mode);
        }
        double jsd = SynopRuntime.opdDivergenceLoss(pol, refp, OpdMode.JENSEN_SHANNON).unwrap();
        assertTrue(jsd >= 0.0);
    }

    @Test
    void panicFirewallHandlesNullPointerAndInvalidShapeWithoutCrashingJvm() {
        // 1. NULL data pointer -> SYNOP_ERR_NULL_POINTER
        SynopResult<Tensor> nullData = Tensor.fromF32(null, new long[] {2L});
        assertTrue(nullData.isErr());
        SynopError nullErr = nullData.error();
        assertEquals(SynopStatus.ERR_NULL_POINTER, nullErr.status());
        assertFalse(nullErr.message().isBlank());
        assertThrows(SynopException.class, nullData::unwrap);

        // 2. Closed tensor handle -> NULL pointer trapped cleanly by PanicFirewall
        Tensor t = Tensor.zerosF32(new long[] {2L}).unwrap();
        t.close();
        t.close(); // idempotent double-close
        assertFalse(t.isValid());
        SynopResult<Long> rankAfterClose = t.rank();
        assertTrue(rankAfterClose.isErr());
        assertEquals(SynopStatus.ERR_NULL_POINTER, rankAfterClose.error().status());

        // 3. Invalid shape (data length 3 != dims 2x2) -> structured error
        SynopResult<Tensor> badShape = Tensor.fromF32(new float[] {1f, 2f, 3f}, new long[] {2L, 2L});
        assertTrue(badShape.isErr());
        assertFalse(badShape.error().status().isOk());
        assertFalse(badShape.error().message().isBlank());

        // 4. Negative dimension in onesF32 -> ERR_INVALID_ARG
        SynopResult<Tensor> negDim = Tensor.onesF32(new long[] {-2L});
        assertTrue(negDim.isErr());
        assertEquals(SynopStatus.ERR_INVALID_ARG, negDim.error().status());
    }
}
