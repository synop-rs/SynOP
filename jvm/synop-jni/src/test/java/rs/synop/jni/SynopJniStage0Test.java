package rs.synop.jni;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import org.junit.jupiter.api.Test;

final class SynopJniStage0Test {

    @Test
    void metadataAndAbiConstantsMatchSsot() {
        String version = SynopJniBridge.versionUtf8();
        assertNotNull(version);
        assertFalse(version.isEmpty(), "versionUtf8 should be non-empty");
        assertEquals(0x00010300, SynopJniBridge.abiVersion());
        assertEquals(63, SynopJniBridge.coreOpCount());

        SynopJniBridge.clearLastError();
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.lastErrorCode());
        assertEquals("", SynopJniBridge.lastErrorUtf8());
    }

    @Test
    void safetyScalarValidationAndDeviceAddr() {
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.validateFiniteF32(1.5f));
        assertEquals(SynopJniBridge.SYNOP_ERR_NON_FINITE, SynopJniBridge.validateFiniteF32(Float.NaN));
        assertEquals(SynopJniBridge.SYNOP_ERR_NON_FINITE, SynopJniBridge.validateFiniteF32(Float.POSITIVE_INFINITY));

        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.validatePositiveF32(0.25f));
        assertEquals(SynopJniBridge.SYNOP_ERR_OUT_OF_DOMAIN, SynopJniBridge.validatePositiveF32(0.0f));
        assertEquals(SynopJniBridge.SYNOP_ERR_OUT_OF_DOMAIN, SynopJniBridge.validatePositiveF32(-1.0f));

        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.validateUnitIntervalF32(0.0f));
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.validateUnitIntervalF32(0.5f));
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.validateUnitIntervalF32(1.0f));
        assertEquals(SynopJniBridge.SYNOP_ERR_OUT_OF_DOMAIN, SynopJniBridge.validateUnitIntervalF32(1.2f));

        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.validateLogProbF32(-0.5f));
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.validateLogProbF32(0.0f));
        assertEquals(SynopJniBridge.SYNOP_ERR_OUT_OF_DOMAIN, SynopJniBridge.validateLogProbF32(0.1f));

        assertFalse(SynopJniBridge.isValidDeviceAddr(0L));
        assertTrue(SynopJniBridge.isValidDeviceAddr(0x1000L));

        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.numericStatusClear());
        assertTrue(SynopJniBridge.numericStatusIsClean());
    }

    @Test
    void directByteBufferFiniteTensorRoundTripAndMatmul() {
        ByteBuffer bufA = SynopJniBridge.allocateDirectFloatBuffer(new float[] {1.0f, 2.0f, 3.0f, 4.0f});
        ByteBuffer bufB = SynopJniBridge.allocateDirectFloatBuffer(new float[] {5.0f, 6.0f, 7.0f, 8.0f});
        long[] dims = new long[] {2L, 2L};

        long[] handleA = new long[1];
        long[] handleB = new long[1];
        long[] handleSum = new long[1];
        long[] handleMm = new long[1];

        try {
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorFromDirectF32Finite(bufA, 4, dims, handleA)
            );
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorFromDirectF32Finite(bufB, 4, dims, handleB)
            );
            assertTrue(handleA[0] != 0L);
            assertTrue(handleB[0] != 0L);
            assertEquals(4L, SynopJniBridge.tensorNumel(handleA[0]));

            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorAddFinite(handleA[0], handleB[0], handleSum)
            );
            assertEquals(4L, SynopJniBridge.tensorNumel(handleSum[0]));

            ByteBuffer outSum = SynopJniBridge.allocateDirectFloatBuffer(4);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(handleSum[0], outSum, 4)
            );
            assertArrayEquals(
                    new float[] {6.0f, 8.0f, 10.0f, 12.0f},
                    SynopJniBridge.readDirectFloatBuffer(outSum, 4),
                    1e-6f
            );

            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorMatmul(handleA[0], handleB[0], false, handleMm)
            );
            ByteBuffer outMm = SynopJniBridge.allocateDirectFloatBuffer(4);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(handleMm[0], outMm, 4)
            );
            // [[1, 2], [3, 4]] @ [[5, 6], [7, 8]] = [[19, 22], [43, 50]]
            assertArrayEquals(
                    new float[] {19.0f, 22.0f, 43.0f, 50.0f},
                    SynopJniBridge.readDirectFloatBuffer(outMm, 4),
                    1e-5f
            );
        } finally {
            SynopJniBridge.tensorFree(handleMm[0]);
            SynopJniBridge.tensorFree(handleSum[0]);
            SynopJniBridge.tensorFree(handleB[0]);
            SynopJniBridge.tensorFree(handleA[0]);
        }
    }

    @Test
    void directByteBufferRejectsNonFiniteAndPopulatesLastError() {
        SynopJniBridge.clearLastError();
        ByteBuffer badBuf = SynopJniBridge.allocateDirectFloatBuffer(new float[] {1.0f, Float.NaN, 3.0f, 4.0f});
        long[] outHandle = new long[1];

        int status = SynopJniBridge.tensorFromDirectF32Finite(badBuf, 4, new long[] {2L, 2L}, outHandle);
        assertEquals(SynopJniBridge.SYNOP_ERR_NON_FINITE, status);
        assertEquals(0L, outHandle[0]);
        assertEquals(SynopJniBridge.SYNOP_ERR_NON_FINITE, SynopJniBridge.lastErrorCode());
        String errMsg = SynopJniBridge.lastErrorUtf8();
        assertNotNull(errMsg);
        assertFalse(errMsg.isEmpty(), "lastErrorUtf8 should describe the NaN failure");

        // Non-direct heap ByteBuffer must also be rejected cleanly.
        ByteBuffer heapBuf = ByteBuffer.allocate(16);
        int heapStatus = SynopJniBridge.tensorFromDirectF32Finite(heapBuf, 4, new long[] {4L}, outHandle);
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, heapStatus);
    }

    @Test
    void causalMaskAdditiveMaskAndMaskSafeSoftmaxProduceExactProbabilities() {
        final int seqLen = 3;
        final int numel = seqLen * seqLen;
        // Uniform zero logits: causal softmax row i must assign 1/(i+1) to cols 0..i and 0 to cols > i.
        ByteBuffer logitsBuf = SynopJniBridge.allocateDirectFloatBuffer(new float[numel]);
        long[] dims = new long[] {seqLen, seqLen};

        long[] logitsHandle = new long[1];
        long[] maskHandle = new long[1];
        long[] maskedHandle = new long[1];
        long[] probsHandle = new long[1];

        try {
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorFromDirectF32Finite(logitsBuf, numel, dims, logitsHandle)
            );
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCausalMaskF32(seqLen, maskHandle)
            );
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorApplyAdditiveMask(logitsHandle[0], maskHandle[0], maskedHandle)
            );
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorSoftmaxMaskSafe(maskedHandle[0], probsHandle)
            );

            ByteBuffer outProbs = SynopJniBridge.allocateDirectFloatBuffer(numel);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(probsHandle[0], outProbs, numel)
            );
            float[] probs = SynopJniBridge.readDirectFloatBuffer(outProbs, numel);
            float[] expected = new float[] {
                1.0f, 0.0f, 0.0f,
                0.5f, 0.5f, 0.0f,
                1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f
            };
            assertArrayEquals(expected, probs, 1e-5f);

            for (int r = 0; r < seqLen; r++) {
                float rowSum = 0.0f;
                for (int c = 0; c < seqLen; c++) {
                    float p = probs[r * seqLen + c];
                    assertTrue(Float.isFinite(p) && p >= 0.0f && p <= 1.0f);
                    rowSum += p;
                }
                assertEquals(1.0f, rowSum, 1e-5f);
            }
        } finally {
            SynopJniBridge.tensorFree(probsHandle[0]);
            SynopJniBridge.tensorFree(maskedHandle[0]);
            SynopJniBridge.tensorFree(maskHandle[0]);
            SynopJniBridge.tensorFree(logitsHandle[0]);
        }
    }

    @Test
    void rlGrpoLossProducesFiniteMetrics() {
        float[] policy = new float[] {-0.8f, -1.1f, -0.4f, -1.5f};
        float[] oldProbs = new float[] {-0.9f, -1.0f, -0.5f, -1.4f};
        float[] refProbs = new float[] {-1.0f, -1.0f, -0.6f, -1.3f};
        float[] adv = new float[] {1.0f, -0.5f, 0.75f, -1.25f};
        double[] out5 = new double[5];

        double klBeta = 0.04;
        int status = SynopJniBridge.rlGrpoLoss(policy, oldProbs, refProbs, adv, 0.2, 0.2, klBeta, out5);
        assertEquals(SynopJniBridge.SYNOP_OK, status);

        for (int i = 0; i < 5; i++) {
            assertTrue(Double.isFinite(out5[i]), "GRPO output index " + i + " must be finite");
        }
        double totalLoss = out5[0];
        double policyLoss = out5[1];
        double klLoss = out5[2];
        double clipFraction = out5[3];
        double approxKl = out5[4];

        assertTrue(clipFraction >= 0.0 && clipFraction <= 1.0, "clip_fraction must be in [0, 1]");
        assertTrue(approxKl >= 0.0, "approx_kl should be non-negative");
        assertTrue(klLoss >= 0.0, "kl_loss should be non-negative");
        assertEquals(policyLoss + klBeta * klLoss, totalLoss, 1e-6);
    }
}
