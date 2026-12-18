package rs.synop.jni;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import org.junit.jupiter.api.Test;

final class SynopJniStage3Test {

    @Test
    void visionArgb8888ToNchwF32AndBoxNmsWorkLive() {
        // 2x2 Android ARGB_8888 pixels: red, green, blue, white
        int[] argb = new int[] {
                0xFFFF0000,
                0xFF00FF00,
                0xFF0000FF,
                0xFFFFFFFF
        };
        long[] imgH = new long[1];
        try {
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.visionArgb8888ToNchwF32(argb, 2, 2, imgH));
            assertTrue(imgH[0] != 0L);
            assertEquals(12L, SynopJniBridge.tensorNumel(imgH[0]));

            ByteBuffer buf = SynopJniBridge.allocateDirectFloatBuffer(12);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(imgH[0], buf, 12));
            float[] nchw = SynopJniBridge.readDirectFloatBuffer(buf, 12);
            // R plane: [1, 0, 0, 1]
            assertEquals(1.0f, nchw[0], 1e-5f);
            assertEquals(0.0f, nchw[1], 1e-5f);
            assertEquals(0.0f, nchw[2], 1e-5f);
            assertEquals(1.0f, nchw[3], 1e-5f);
            // G plane: [0, 1, 0, 1]
            assertEquals(0.0f, nchw[4], 1e-5f);
            assertEquals(1.0f, nchw[5], 1e-5f);
            assertEquals(0.0f, nchw[6], 1e-5f);
            assertEquals(1.0f, nchw[7], 1e-5f);
            // B plane: [0, 0, 1, 1]
            assertEquals(0.0f, nchw[8], 1e-5f);
            assertEquals(0.0f, nchw[9], 1e-5f);
            assertEquals(1.0f, nchw[10], 1e-5f);
            assertEquals(1.0f, nchw[11], 1e-5f);

            // Error cases
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                    SynopJniBridge.visionArgb8888ToNchwF32(null, 2, 2, imgH));
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                    SynopJniBridge.visionArgb8888ToNchwF32(argb, 0, 2, imgH));
        } finally {
            SynopJniBridge.tensorFree(imgH[0]);
        }

        // Vision 2D NMS
        float[] boxes = new float[] {
                0f, 0f, 10f, 10f,
                1f, 1f, 11f, 11f,
                50f, 50f, 60f, 60f
        };
        float[] scores = new float[] {0.95f, 0.85f, 0.70f};
        int[] keptIdx = new int[3];
        int kept = SynopJniBridge.visionBoxNms(boxes, scores, 0.5f, keptIdx);
        assertEquals(2, kept);
        assertEquals(0, keptIdx[0]);
        assertEquals(2, keptIdx[1]);
        assertEquals(-SynopJniBridge.SYNOP_ERR_NULL_POINTER, SynopJniBridge.visionBoxNms(null, scores, 0.5f, keptIdx));
        assertEquals(-SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.visionBoxNms(new float[5], scores, 0.5f, keptIdx));
    }

    @Test
    void audioPcm16ToMonoTensorF32AndLogMelSpectrogramWorkLive() {
        // Stereo 512-frame PCM16 sine wave (interleaved L/R)
        int frames = 512;
        short[] stereoPcm = new short[frames * 2];
        for (int i = 0; i < frames; i++) {
            short s = (short) Math.round(16384.0 * Math.sin(2.0 * Math.PI * 440.0 * i / 16000.0));
            stereoPcm[i * 2] = s;
            stereoPcm[i * 2 + 1] = s;
        }
        long[] wfH = new long[1];
        long[] melH = new long[1];
        try {
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.audioPcm16ToMonoTensorF32(stereoPcm, 2, wfH));
            assertTrue(wfH[0] != 0L);
            assertEquals(512L, SynopJniBridge.tensorNumel(wfH[0]));

            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.audioLogMelSpectrogram(wfH[0], 16000, 64, 16, 16, melH));
            assertTrue(melH[0] != 0L);
            long melNumel = SynopJniBridge.tensorNumel(melH[0]);
            assertTrue(melNumel > 0L);

            ByteBuffer melOut = SynopJniBridge.allocateDirectFloatBuffer((int) melNumel);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(melH[0], melOut, (int) melNumel));
            float[] melVals = SynopJniBridge.readDirectFloatBuffer(melOut, (int) melNumel);
            for (float v : melVals) {
                assertTrue(Float.isFinite(v));
            }

            // Error checks
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                    SynopJniBridge.audioPcm16ToMonoTensorF32(null, 1, wfH));
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                    SynopJniBridge.audioPcm16ToMonoTensorF32(stereoPcm, 0, wfH));
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                    SynopJniBridge.audioLogMelSpectrogram(0L, 16000, 64, 16, 16, melH));
        } finally {
            SynopJniBridge.tensorFree(melH[0]);
            SynopJniBridge.tensorFree(wfH[0]);
        }
    }

    @Test
    void threeDCameraRender3dgsWorksLive() {
        float[] means = new float[] {0f, 0f, 3f, 0.2f, -0.2f, 4f};
        float[] scales = new float[] {-1f, -1f, -1f, -1f, -1f, -1f};
        float[] quats = new float[] {1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f};
        float[] opacities = new float[] {1.0f, 0.8f};
        float[] colors = new float[] {0.5f, 0.2f, 0.1f, 0.1f, 0.6f, 0.3f};
        // K (3x3 row-major) + pose (qw, qx, qy, qz, tx, ty, tz)
        float[] intrinsicsAndPose = new float[] {
                8f, 0f, 4f,
                0f, 8f, 4f,
                0f, 0f, 1f,
                1f, 0f, 0f, 0f,
                0f, 0f, 0f
        };

        long[] imgH = new long[1];
        long[] defaultCamImgH = new long[1];
        try {
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.threeDCameraRender3dgs(
                            means, scales, quats, opacities, colors, intrinsicsAndPose, 8, 8, imgH));
            assertTrue(imgH[0] != 0L);
            assertEquals(8L * 8L * 3L, SynopJniBridge.tensorNumel(imgH[0]));

            ByteBuffer imgBuf = SynopJniBridge.allocateDirectFloatBuffer(8 * 8 * 3);
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.tensorCopyToDirectF32(imgH[0], imgBuf, 8 * 8 * 3));
            float[] pixels = SynopJniBridge.readDirectFloatBuffer(imgBuf, 8 * 8 * 3);
            for (float p : pixels) {
                assertTrue(Float.isFinite(p));
            }

            // Also verify null intrinsics9AndPose7 (identity camera fallback)
            assertEquals(
                    SynopJniBridge.SYNOP_OK,
                    SynopJniBridge.threeDCameraRender3dgs(
                            means, scales, quats, opacities, colors, null, 8, 8, defaultCamImgH));
            assertEquals(8L * 8L * 3L, SynopJniBridge.tensorNumel(defaultCamImgH[0]));

            assertEquals(
                    SynopJniBridge.SYNOP_ERR_NULL_POINTER,
                    SynopJniBridge.threeDCameraRender3dgs(null, scales, quats, opacities, colors, null, 8, 8, imgH));
            assertEquals(
                    SynopJniBridge.SYNOP_ERR_INVALID_ARG,
                    SynopJniBridge.threeDCameraRender3dgs(means, scales, quats, opacities, colors, new float[4], 8, 8, imgH));
        } finally {
            SynopJniBridge.tensorFree(defaultCamImgH[0]);
            SynopJniBridge.tensorFree(imgH[0]);
        }
    }

    @Test
    void allSixLayer3CatalogCountsMatchLiveRustFfi() {
        int[] visionCat = new int[SynopJniBridge.VISION_LAYER_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.visionCatalogCounts(visionCat));
        assertEquals(43, visionCat[0]);
        assertTrue(visionCat[1] >= 8);
        assertEquals(SynopJniBridge.SYNOP_ERR_NULL_POINTER, SynopJniBridge.visionCatalogCounts(null));
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.visionCatalogCounts(new int[4]));

        int[] audioCat = new int[SynopJniBridge.AUDIO_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.audioCatalogCounts(audioCat));
        assertEquals(42, audioCat[0]);
        assertEquals(24, audioCat[1]);
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.audioCatalogCounts(new int[4]));

        int[] threeDCat = new int[SynopJniBridge.THREE_D_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.threeDCatalogCounts(threeDCat));
        assertEquals(13, threeDCat[0]);
        assertTrue(threeDCat[1] > 0);
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.threeDCatalogCounts(new int[4]));

        int[] autogradCat = new int[SynopJniBridge.AUTOGRAD_RUNTIME_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.autogradCatalogCounts(autogradCat));
        assertTrue(autogradCat[0] > 0);
        assertTrue(autogradCat[1] > 0);
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.autogradCatalogCounts(new int[2]));

        int[] nnCat = new int[SynopJniBridge.NN_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.nnCatalogCounts(nnCat));
        assertTrue(nnCat[0] > 0);
        assertTrue(nnCat[1] > 0);
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.nnCatalogCounts(new int[4]));

        int[] inspectCat = new int[SynopJniBridge.INSPECT_RUNTIME_CATALOG_LEN];
        assertEquals(SynopJniBridge.SYNOP_OK, SynopJniBridge.inspectCatalogCounts(inspectCat));
        assertTrue(inspectCat[0] > 0);
        assertTrue(inspectCat[1] > 0);
        assertEquals(SynopJniBridge.SYNOP_ERR_INVALID_ARG, SynopJniBridge.inspectCatalogCounts(new int[2]));
    }
}
