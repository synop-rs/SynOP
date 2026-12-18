package rs.synop.jni;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import org.junit.jupiter.api.Test;

final class SynopJniStage1Test {

    @Test
    void maskSafeTensorCreationAndLogSoftmaxMaskSafePreserveNegInfMasks() {
        final int seqLen = 2;
        final int numel = seqLen * seqLen;
        // Row 0: [1.0, -Inf] -> log_softmax = [0.0, -Inf]
        // Row 1: [0.0,  0.0] -> log_softmax = [-ln(2), -ln(2)]
        float[] maskedLogits = new float[] {
            1.0f, Float.NEGATIVE_INFINITY,
            0.0f, 0.0f
        };
        ByteBuffer buf = SynopJniBridge.allocateDirectFloatBuffer(maskedLogits);
        long[] dims = new long[] {seqLen, seqLen};

        long[] inHandle = new long[1];
        long[] outHandle = new long[1];

        try {
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorFromDirectF32MaskSafe(buf, numel, dims, inHandle)
            );
            assertTrue(inHandle[0] != 0L);

            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorLogSoftmaxMaskSafe(inHandle[0], outHandle)
            );
            assertTrue(outHandle[0] != 0L);

            ByteBuffer outBuf = SynopJniBridge.allocateDirectFloatBuffer(numel);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(outHandle[0], outBuf, numel)
            );
            float[] logProbs = SynopJniBridge.readDirectFloatBuffer(outBuf, numel);
            float negLn2 = (float) -Math.log(2.0);
            assertEquals(0.0f, logProbs[0], 1e-5f);
            assertEquals(Float.NEGATIVE_INFINITY, logProbs[1]);
            assertEquals(negLn2, logProbs[2], 1e-5f);
            assertEquals(negLn2, logProbs[3], 1e-5f);
        } finally {
            SynopJniBridge.tensorFree(outHandle[0]);
            SynopJniBridge.tensorFree(inHandle[0]);
        }

        // MaskSafe must still reject NaN and +Infinity.
        ByteBuffer nanBuf = SynopJniBridge.allocateDirectFloatBuffer(new float[] {0.0f, Float.NaN});
        long[] badHandle = new long[1];
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NON_FINITE,
                SynopJniBridge.tensorFromDirectF32MaskSafe(nanBuf, 2, new long[] {2L}, badHandle)
        );
        assertEquals(0L, badHandle[0]);

        ByteBuffer posInfBuf =
                SynopJniBridge.allocateDirectFloatBuffer(new float[] {0.0f, Float.POSITIVE_INFINITY});
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NON_FINITE,
                SynopJniBridge.tensorFromDirectF32MaskSafe(posInfBuf, 2, new long[] {2L}, badHandle)
        );
        assertEquals(0L, badHandle[0]);
    }

    @Test
    void rlOpdDivergenceLossWorksAcrossAllModesAndValidatesArguments() {
        float[] student = new float[] {-1.0f, -0.8f, -1.2f, -0.5f};
        float[] teacher = new float[] {-1.1f, -0.9f, -1.0f, -0.6f};
        double[] outLoss = new double[1];

        for (int mode : new int[] {
            SynopJniBridge.OPD_MODE_REVERSE_KL,
            SynopJniBridge.OPD_MODE_FORWARD_KL,
            SynopJniBridge.OPD_MODE_JENSEN_SHANNON
        }) {
            outLoss[0] = Double.NaN;
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.rlOpdDivergenceLoss(student, teacher, mode, outLoss)
            );
            assertTrue(Double.isFinite(outLoss[0]), "OPD loss must be finite for mode " + mode);
        }

        assertEquals(
                SynopJniBridge.SYNOP_OK,
                SynopJniBridge.rlOpdDivergenceLoss(
                        student, teacher, SynopJniBridge.OPD_MODE_JENSEN_SHANNON, outLoss)
        );
        assertTrue(outLoss[0] >= 0.0, "JSD must be non-negative");

        // Error handling checks
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                SynopJniBridge.rlOpdDivergenceLoss(null, teacher, 0, outLoss)
        );
        assertEquals(
                SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.rlOpdDivergenceLoss(student, new float[] {-1.0f}, 0, outLoss)
        );
        assertEquals(
                SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.rlOpdDivergenceLoss(student, teacher, -1, outLoss)
        );
    }

    @Test
    void foundationCountsAndCatalogsMatchLiveRustFfi() {
        int dtypes = SynopJniBridge.dtypeCount();
        assertTrue(dtypes >= 30, "expected >= 30 scalar dtypes, got " + dtypes);

        int quantSchemes = SynopJniBridge.quantSchemeCount();
        assertTrue(quantSchemes >= 10, "expected >= 10 quant schemes, got " + quantSchemes);

        int[] codecCounts = new int[SynopJniBridge.DTYPE_CODEC_CATALOG_LEN];
        assertEquals(
                SynopJniBridge.SYNOP_OK,
                SynopJniBridge.dtypeCodecCatalogCounts(codecCounts)
        );
        assertEquals(4, codecCounts[0]);  // complex32_bytes
        assertEquals(8, codecCounts[1]);  // complex64_bytes
        assertEquals(16, codecCounts[2]); // complex128_bytes
        assertEquals(32, codecCounts[3]); // complex256_bytes
        for (int i = 0; i < codecCounts.length; i++) {
            assertTrue(codecCounts[i] > 0, "codec catalog field " + i + " must be > 0");
        }
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                SynopJniBridge.dtypeCodecCatalogCounts(null)
        );
        assertEquals(
                SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.dtypeCodecCatalogCounts(new int[4])
        );

        int[] slotCounts = new int[SynopJniBridge.OPSCHEMA_SLOT_CATALOG_LEN];
        assertEquals(
                SynopJniBridge.SYNOP_OK,
                SynopJniBridge.opSchemaSlotCatalogCounts(slotCounts)
        );
        assertEquals(SynopJniBridge.abiVersion(), slotCounts[0]);
        assertEquals(SynopJniBridge.coreOpCount(), slotCounts[1]);
        assertTrue(slotCounts[2] >= slotCounts[1], "core_op_slots_len >= core_op_table_len");
        assertEquals(slotCounts[1], slotCounts[3]); // active_slot_count == core_op_table_len
        for (int i = 4; i < slotCounts.length; i++) {
            assertTrue(slotCounts[i] > 0, "opschema ID size field " + i + " must be > 0");
        }
        assertEquals(
                SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.opSchemaSlotCatalogCounts(new int[3])
        );
    }

    @Test
    void halCpuIsaGpuArchSmVersionAndAbiCatalogWorkLive() {
        int[] cpuIsa = new int[SynopJniBridge.HAL_CPU_ISA_SUMMARY_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.halCpuIsaSummary(cpuIsa));
        assertTrue(cpuIsa[0] >= 4, "vector_width_bytes must be >= 4");
        assertTrue(cpuIsa[1] == 0 || cpuIsa[1] == 1);
        assertTrue(cpuIsa[2] == 0 || cpuIsa[2] == 1);
        assertTrue(cpuIsa[3] == 0 || cpuIsa[3] == 1);
        assertEquals(
                SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.halCpuIsaSummary(new int[2])
        );

        assertEquals(70, SynopJniBridge.halGpuArchSmVersion(70));
        assertEquals(80, SynopJniBridge.halGpuArchSmVersion(80));
        assertEquals(90, SynopJniBridge.halGpuArchSmVersion(90));
        assertEquals(100, SynopJniBridge.halGpuArchSmVersion(100));
        assertEquals(120, SynopJniBridge.halGpuArchSmVersion(120));
        assertEquals(-1, SynopJniBridge.halGpuArchSmVersion(-1));

        int[] halCat = new int[SynopJniBridge.HAL_ABI_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.halAbiCatalogCounts(halCat));
        assertNotEquals(halCat[0], halCat[1]); // f32 != f16
        assertNotEquals(halCat[0], halCat[2]); // f32 != bf16
        assertNotEquals(halCat[0], halCat[3]); // f32 != u8
        for (int i = 5; i <= 12; i++) {
            assertTrue(halCat[i] > 0, "HAL vtable size field " + i + " must be > 0");
        }
        assertEquals(149, halCat[13]); // pub_use_symbol_count == 149
        assertEquals(
                SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                SynopJniBridge.halAbiCatalogCounts(null)
        );
        assertEquals(
                SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                SynopJniBridge.halAbiCatalogCounts(new int[10])
        );
    }
}
