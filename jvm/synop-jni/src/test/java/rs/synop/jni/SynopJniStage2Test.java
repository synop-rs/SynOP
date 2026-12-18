package rs.synop.jni;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import org.junit.jupiter.api.Test;

final class SynopJniStage2Test {

    @Test
    void computeRmsNormSiluGeluAndFlashAttnResolveVersionWorkLive() {
        float[] xVals = new float[] {1.0f, -1.0f, 2.0f, 0.0f};
        float[] wVals = new float[] {1.0f, 1.0f, 1.0f, 1.0f};
        ByteBuffer xBuf = SynopJniBridge.allocateDirectFloatBuffer(xVals);
        ByteBuffer wBuf = SynopJniBridge.allocateDirectFloatBuffer(wVals);

        long[] xH = new long[1];
        long[] wH = new long[1];
        long[] rmsH = new long[1];
        long[] siluH = new long[1];
        long[] geluH = new long[1];

        try {
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorFromDirectF32Finite(xBuf, 4, new long[] {1L, 4L}, xH));
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorFromDirectF32Finite(wBuf, 4, new long[] {4L}, wH));

            // RMSNorm: rms = sqrt((1 + 1 + 4 + 0)/4) = sqrt(1.5)
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.computeRmsNorm(xH[0], wH[0], 1e-6f, rmsH));
            assertTrue(rmsH[0] != 0L);
            ByteBuffer rmsOut = SynopJniBridge.allocateDirectFloatBuffer(4);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(rmsH[0], rmsOut, 4));
            float[] rmsArr = SynopJniBridge.readDirectFloatBuffer(rmsOut, 4);
            float invRms = (float) (1.0 / Math.sqrt(1.5 + 1e-6));
            assertEquals(1.0f * invRms, rmsArr[0], 1e-4f);
            assertEquals(-1.0f * invRms, rmsArr[1], 1e-4f);
            assertEquals(2.0f * invRms, rmsArr[2], 1e-4f);
            assertEquals(0.0f, rmsArr[3], 1e-5f);

            // SiLU: x * sigmoid(x)
            assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.computeSilu(xH[0], siluH));
            assertTrue(siluH[0] != 0L);
            ByteBuffer siluOut = SynopJniBridge.allocateDirectFloatBuffer(4);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(siluH[0], siluOut, 4));
            float[] siluArr = SynopJniBridge.readDirectFloatBuffer(siluOut, 4);
            assertEquals((float) (1.0 / (1.0 + Math.exp(-1.0))), siluArr[0], 1e-4f);
            assertEquals(0.0f, siluArr[3], 1e-5f);

            // GELU
            assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.computeGelu(xH[0], geluH));
            assertTrue(geluH[0] != 0L);
            ByteBuffer geluOut = SynopJniBridge.allocateDirectFloatBuffer(4);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(geluH[0], geluOut, 4));
            float[] geluArr = SynopJniBridge.readDirectFloatBuffer(geluOut, 4);
            assertTrue(geluArr[0] > 0.8f && geluArr[0] < 0.86f);
            assertEquals(0.0f, geluArr[3], 1e-5f);
        } finally {
            SynopJniBridge.tensorFree(geluH[0]);
            SynopJniBridge.tensorFree(siluH[0]);
            SynopJniBridge.tensorFree(rmsH[0]);
            SynopJniBridge.tensorFree(wH[0]);
            SynopJniBridge.tensorFree(xH[0]);
        }

        // FlashAttention version resolution (null = auto-resolve, or explicit version string)
        String fa90 = SynopJniBridge.computeFlashAttnResolveVersion(9, 0, null);
        assertNotNull(fa90);
        assertFalse(fa90.isEmpty(), "SM 9.0 auto FlashAttention version must be non-empty");
        String fa90Explicit = SynopJniBridge.computeFlashAttnResolveVersion(9, 0, "fa3");
        assertNotNull(fa90Explicit);
        assertFalse(fa90Explicit.isEmpty());
        String fa100 = SynopJniBridge.computeFlashAttnResolveVersion(10, 0, null);
        assertNotNull(fa100);
        assertFalse(fa100.isEmpty());
        assertEquals("", SynopJniBridge.computeFlashAttnResolveVersion(-1, 0, null));
    }

    @Test
    void allLayer1AndLayer2CatalogCountsMatchLiveRustFfi() {
        int[] computeCat = new int[SynopJniBridge.COMPUTE_KERNEL_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.computeKernelCatalogCounts(computeCat));
        assertEquals(331, computeCat[0]);
        for (int i = 1; i < computeCat.length; i++) {
            assertTrue(computeCat[i] > 0, "compute catalog field " + i + " must be > 0");
        }
        assertEquals(SynopJniBridge.SYNOP_ERR_NULL_POINTER, SynopJniBridge.computeKernelCatalogCounts(null));
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.computeKernelCatalogCounts(new int[4]));

        int[] distCat = new int[SynopJniBridge.DIST_RUNTIME_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.distCatalogCounts(distCat));
        assertEquals(53, distCat[0]);
        assertTrue(distCat[2] > 0); // nccl_unique_id_bytes
        assertTrue(distCat[3] > 0); // nccl_vtable_bytes
        assertTrue(distCat[4] > 0); // reduce_op_count
        assertTrue(distCat[5] > 0); // parallelism_mode_count
        assertTrue(distCat[6] == 0 || distCat[6] == 1);
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.distCatalogCounts(new int[3]));

        int[] graphCat = new int[SynopJniBridge.GRAPH_COMPILER_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.graphCatalogCounts(graphCat));
        assertEquals(59, graphCat[0]);
        assertTrue(graphCat[2] > 0); // codegen_target_count
        assertTrue(graphCat[3] > 0); // attention_mask_count
        assertTrue(graphCat[4] > 0); // jit_tier_count
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.graphCatalogCounts(new int[3]));

        int[] tensorCat = new int[SynopJniBridge.TENSOR_BACKEND_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.tensorCatalogCounts(tensorCat));
        assertTrue(tensorCat[0] > 0); // cusolver_vtable_bytes
        assertTrue(tensorCat[3] > 0); // tensor_meta_bytes
        assertEquals(45, tensorCat[4]); // pub_use_symbol_count
        assertEquals(1, tensorCat[5]);  // linalg_backends_registered
        assertEquals(1, tensorCat[6]);  // sparse_spatial_backends_registered
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.tensorCatalogCounts(new int[3]));

        int[] ioCat = new int[SynopJniBridge.IO_FORMAT_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.ioCatalogCounts(ioCat));
        assertEquals(0, ioCat[0]); // ggml_type_f32
        assertTrue(ioCat[9] > 0);  // gguf_tensor_info_bytes
        assertTrue(ioCat[13] > 0); // mmap_file_bytes
        assertEquals(29, ioCat[14]); // pub_use_symbol_count
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.ioCatalogCounts(new int[5]));
    }

    @Test
    void linalgCholeskySolveSlogdetAndSafetensorsRoundtripWorkLive() {
        // SPD 2x2: A = [[4, 2], [2, 3]], det = 8; b = [8, 7] -> x = [1.25, 1.5]
        ByteBuffer aBuf = SynopJniBridge.allocateDirectFloatBuffer(new float[] {4f, 2f, 2f, 3f});
        ByteBuffer bBuf = SynopJniBridge.allocateDirectFloatBuffer(new float[] {8f, 7f});

        long[] aH = new long[1];
        long[] bH = new long[1];
        long[] cholH = new long[1];
        long[] solH = new long[1];
        long[] reloadedH = new long[1];

        try {
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorFromDirectF32Finite(aBuf, 4, new long[] {2L, 2L}, aH));
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorFromDirectF32Finite(bBuf, 2, new long[] {2L, 1L}, bH));

            // Cholesky
            assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.linalgCholesky(aH[0], cholH));
            assertTrue(cholH[0] != 0L);
            ByteBuffer cholOut = SynopJniBridge.allocateDirectFloatBuffer(4);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(cholH[0], cholOut, 4));
            float[] lVals = SynopJniBridge.readDirectFloatBuffer(cholOut, 4);
            assertEquals(2.0f, lVals[0], 1e-4f);
            assertEquals(0.0f, lVals[1], 1e-4f);
            assertEquals(1.0f, lVals[2], 1e-4f);
            assertEquals((float) Math.sqrt(2.0), lVals[3], 1e-4f);

            // Solve
            assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.linalgSolve(aH[0], bH[0], solH));
            assertTrue(solH[0] != 0L);
            ByteBuffer solOut = SynopJniBridge.allocateDirectFloatBuffer(2);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(solH[0], solOut, 2));
            assertArrayEquals(
                    new float[] {1.25f, 1.5f},
                    SynopJniBridge.readDirectFloatBuffer(solOut, 2),
                    1e-4f);

            // Slogdet
            double[] sd = new double[2];
            assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.linalgSlogdet(aH[0], sd));
            assertEquals(1.0, sd[0], 1e-6);
            assertEquals(Math.log(8.0), sd[1], 1e-4);
            assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.linalgSlogdet(aH[0], new double[1]));

            // Safetensors serialize -> verify roundtrip -> deserialize single
            byte[] stBytes = SynopJniBridge.ioSafetensorsSerializeSingle("mobile.weight", aH[0]);
            assertNotNull(stBytes);
            assertTrue(stBytes.length > 32);

            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.ioSafetensorsVerifyRoundtrip(stBytes));

            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.ioSafetensorsDeserializeSingle(stBytes, "mobile.weight", reloadedH));
            assertTrue(reloadedH[0] != 0L);
            ByteBuffer reloadedOut = SynopJniBridge.allocateDirectFloatBuffer(4);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(reloadedH[0], reloadedOut, 4));
            assertArrayEquals(
                    new float[] {4f, 2f, 2f, 3f},
                    SynopJniBridge.readDirectFloatBuffer(reloadedOut, 4),
                    1e-6f);

            // Error cases
            assertNull(SynopJniBridge.ioSafetensorsSerializeSingle(null, aH[0]));
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                    SynopJniBridge.ioSafetensorsVerifyRoundtrip(null));
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                    SynopJniBridge.ioSafetensorsVerifyRoundtrip(new byte[] {1, 2, 3}));
        } finally {
            SynopJniBridge.tensorFree(reloadedH[0]);
            SynopJniBridge.tensorFree(solH[0]);
            SynopJniBridge.tensorFree(cholH[0]);
            SynopJniBridge.tensorFree(bH[0]);
            SynopJniBridge.tensorFree(aH[0]);
        }
    }
}
