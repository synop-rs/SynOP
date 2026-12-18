package rs.synop.kmp

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class Stage3KmpTest {

    @Test
    fun visionArgb8888ToNchwF32ProducesExactRgbPlanesAndRejectsInvalidDims() {
        // 2x2 ARGB8888 bitmap: red, green, blue, white
        val argb = intArrayOf(
            0xFFFF0000.toInt(),
            0xFF00FF00.toInt(),
            0xFF0000FF.toInt(),
            0xFFFFFFFF.toInt(),
        )

        SynopVisionMobile.argb8888ToNchwF32(argb, width = 2, height = 2).unwrap().use { img ->
            assertEquals(4, img.rank())
            assertEquals(12L, img.numel())
            assertTrue(longArrayOf(1L, 3L, 2L, 2L).contentEquals(img.shape()))

            val nchw = img.toFloatArray()
            assertEquals(12, nchw.size)
            // R plane: [1, 0, 0, 1]
            assertTrue(abs(nchw[0] - 1.0f) < 1e-5f)
            assertTrue(abs(nchw[1] - 0.0f) < 1e-5f)
            assertTrue(abs(nchw[2] - 0.0f) < 1e-5f)
            assertTrue(abs(nchw[3] - 1.0f) < 1e-5f)
            // G plane: [0, 1, 0, 1]
            assertTrue(abs(nchw[4] - 0.0f) < 1e-5f)
            assertTrue(abs(nchw[5] - 1.0f) < 1e-5f)
            assertTrue(abs(nchw[6] - 0.0f) < 1e-5f)
            assertTrue(abs(nchw[7] - 1.0f) < 1e-5f)
            // B plane: [0, 0, 1, 1]
            assertTrue(abs(nchw[8] - 0.0f) < 1e-5f)
            assertTrue(abs(nchw[9] - 0.0f) < 1e-5f)
            assertTrue(abs(nchw[10] - 1.0f) < 1e-5f)
            assertTrue(abs(nchw[11] - 1.0f) < 1e-5f)
        }

        val badWidth = SynopVisionMobile.argb8888ToNchwF32(argb, width = 0, height = 2)
        assertTrue(badWidth.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, badWidth.errorOrNull()?.status)

        val shortPixels = SynopVisionMobile.argb8888ToNchwF32(intArrayOf(0), width = 2, height = 2)
        assertTrue(shortPixels.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, shortPixels.errorOrNull()?.status)
    }

    @Test
    fun visionBoxNmsSuppressesOverlappingBoxAndValidatesInputLengths() {
        val boxes = floatArrayOf(
            0.0f, 0.0f, 10.0f, 10.0f,
            1.0f, 1.0f, 11.0f, 11.0f,
            50.0f, 50.0f, 60.0f, 60.0f,
        )
        val scores = floatArrayOf(0.95f, 0.85f, 0.70f)

        val kept = SynopVisionMobile.boxNms(boxes, scores, iouThreshold = 0.5f).unwrap()
        assertEquals(2, kept.size)
        assertEquals(0, kept[0])
        assertEquals(2, kept[1])

        val empty = SynopVisionMobile.boxNms(floatArrayOf(), floatArrayOf(), iouThreshold = 0.5f).unwrap()
        assertEquals(0, empty.size)

        val mismatch = SynopVisionMobile.boxNms(FloatArray(5), scores, iouThreshold = 0.5f)
        assertTrue(mismatch.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, mismatch.errorOrNull()?.status)
    }

    @Test
    fun audioPcm16DownmixAndLogMelSpectrogramWorkLive() {
        // Stereo 512-frame PCM16 sine wave with distinct L/R amplitudes verifying channel averaging.
        val frames = 512
        val stereoPcm = ShortArray(frames * 2)
        for (i in 0 until frames) {
            val s = (16384.0 * sin(2.0 * PI * 440.0 * i / 16000.0)).roundToInt().toShort()
            stereoPcm[i * 2] = s
            stereoPcm[i * 2 + 1] = s
        }
        // Frame 0 test: L = 16384 (0.5), R = 0 (0.0) -> mono mean = 0.25
        stereoPcm[0] = 16384
        stereoPcm[1] = 0

        SynopAudioMobile.pcm16ToMonoTensorF32(stereoPcm, channels = 2).unwrap().use { mono ->
            assertEquals(1, mono.rank())
            assertEquals(frames.toLong(), mono.numel())
            assertTrue(longArrayOf(frames.toLong()).contentEquals(mono.shape()))

            val samples = mono.toFloatArray()
            assertTrue(abs(samples[0] - 0.25f) < 1e-5f, "mono[0]=${samples[0]}")
            for (v in samples) {
                assertTrue(v.isFinite() && v >= -1.0f && v <= 1.0f)
            }

            SynopAudioMobile.logMelSpectrogram(
                waveform = mono.raw,
                sampleRate = 16000,
                nFft = 64,
                hopLength = 16,
                nMels = 16,
            ).unwrap().use { mel ->
                assertEquals(2, mel.rank())
                val shape = mel.shape()
                assertTrue(shape[0] > 0L, "numFrames=${shape[0]}")
                assertEquals(16L, shape[1])
                val melVals = mel.toFloatArray()
                assertEquals((shape[0] * shape[1]).toInt(), melVals.size)
                for (v in melVals) {
                    assertTrue(v.isFinite(), "non-finite mel value: $v")
                }
            }
        }

        val badChannels = SynopAudioMobile.pcm16ToMonoTensorF32(stereoPcm, channels = 0)
        assertTrue(badChannels.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, badChannels.errorOrNull()?.status)
    }

    @Test
    fun threeDRenderGaussianSplatCameraProducesFiniteRgbImageLive() {
        val means = floatArrayOf(0.0f, 0.0f, 3.0f, 0.2f, -0.2f, 4.0f)
        val scales = floatArrayOf(-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f)
        val quats = floatArrayOf(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f)
        val opacities = floatArrayOf(1.0f, 0.8f)
        val colors = floatArrayOf(0.5f, 0.2f, 0.1f, 0.1f, 0.6f, 0.3f)
        val intrinsics = CameraIntrinsicsKmp(
            fx = 8.0f,
            fy = 8.0f,
            cx = 4.0f,
            cy = 4.0f,
            width = 8,
            height = 8,
        )
        val identityPose7 = floatArrayOf(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f)

        SynopThreeDMobile.renderGaussianSplatCamera(
            means = means,
            scales = scales,
            quats = quats,
            opacities = opacities,
            colors = colors,
            intrinsics = intrinsics,
            cameraPose7 = identityPose7,
        ).unwrap().use { img ->
            assertEquals(3, img.rank())
            assertTrue(longArrayOf(8L, 8L, 3L).contentEquals(img.shape()))
            assertEquals(8L * 8L * 3L, img.numel())

            val pixels = img.toFloatArray()
            assertEquals(8 * 8 * 3, pixels.size)
            var maxVal = 0.0f
            for (p in pixels) {
                assertTrue(p.isFinite(), "non-finite pixel: $p")
                if (p > maxVal) maxVal = p
            }
            assertTrue(maxVal > 0.0f, "rendered 3DGS image should contain visible splat color")
        }

        val badPose = SynopThreeDMobile.renderGaussianSplatCamera(
            means = means,
            scales = scales,
            quats = quats,
            opacities = opacities,
            colors = colors,
            intrinsics = intrinsics,
            cameraPose7 = floatArrayOf(1.0f, 0.0f),
        )
        assertTrue(badPose.isErr)
        assertEquals(SynopStatus.ERR_INVALID_ARG, badPose.errorOrNull()?.status)
    }

    @Test
    fun layer3CatalogCountsArePositiveAndMatchLiveRustFfi() {
        val counts = SynopLayer3Catalog.catalogCounts().unwrap()
        assertTrue(counts.autogradSymbolCount > 0, "autogradSymbolCount=${counts.autogradSymbolCount}")
        assertTrue(counts.nnSymbolCount > 0, "nnSymbolCount=${counts.nnSymbolCount}")
        assertTrue(counts.visionSymbolCount > 0, "visionSymbolCount=${counts.visionSymbolCount}")
        assertTrue(counts.audioSymbolCount > 0, "audioSymbolCount=${counts.audioSymbolCount}")
        assertTrue(counts.threeDSymbolCount > 0, "threeDSymbolCount=${counts.threeDSymbolCount}")
        assertTrue(counts.inspectSymbolCount > 0, "inspectSymbolCount=${counts.inspectSymbolCount}")

        assertEquals(55, counts.autogradSymbolCount)
        assertEquals(188, counts.nnSymbolCount)
        assertEquals(43, counts.visionSymbolCount)
        assertEquals(42, counts.audioSymbolCount)
        assertEquals(13, counts.threeDSymbolCount)
        assertEquals(53, counts.inspectSymbolCount)
    }
}
