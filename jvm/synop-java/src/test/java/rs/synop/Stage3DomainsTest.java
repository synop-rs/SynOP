package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.Test;
import rs.synop.audio.Audio;
import rs.synop.audio.AudioCatalog;
import rs.synop.audio.CmvnTransform;
import rs.synop.audio.ComplexSpectrogram;
import rs.synop.audio.ConformerBlock;
import rs.synop.audio.FiniteScalarQuantizer;
import rs.synop.audio.FsqQuantizeOutput;
import rs.synop.audio.GriffinLimVocoder;
import rs.synop.audio.LogMelFrontend;
import rs.synop.audio.MfccFrontend;
import rs.synop.audio.MfccOutput;
import rs.synop.audio.MuLawCodec;
import rs.synop.audio.PitchShiftTransform;
import rs.synop.audio.ResidualVectorQuantizer;
import rs.synop.audio.RnntLossOutput;
import rs.synop.audio.RnntModel;
import rs.synop.audio.RvqQuantizeOutput;
import rs.synop.audio.SincResampler;
import rs.synop.audio.SpecAugmentTransform;
import rs.synop.audio.SpectrogramController;
import rs.synop.audio.StftConfig;
import rs.synop.audio.TimeStretchTransform;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAudio;
import rs.synop.nativeabi.NativeThreeD;
import rs.synop.nativeabi.NativeVision;
import rs.synop.threed.CameraIntrinsics;
import rs.synop.threed.GaussianSplat3dScene;
import rs.synop.threed.HashGridConfig;
import rs.synop.threed.InstantNgpNerfModel;
import rs.synop.threed.PointNet2SetAbstraction;
import rs.synop.threed.ProjectedSplatSet;
import rs.synop.threed.ThreeD;
import rs.synop.threed.ThreeDCatalog;
import rs.synop.threed.ThreeDOutputs.DensifyPruneStats;
import rs.synop.threed.ThreeDOutputs.NerfQueryPointsOutput;
import rs.synop.threed.ThreeDOutputs.NerfRaysRenderOutput;
import rs.synop.threed.ThreeDOutputs.NerfRenderGradsFlat;
import rs.synop.threed.ThreeDOutputs.NerfRenderGradsTensor;
import rs.synop.threed.ThreeDOutputs.NerfRenderOutputFlat;
import rs.synop.threed.ThreeDOutputs.NerfRenderOutputTensor;
import rs.synop.threed.ThreeDOutputs.PointNet2Output;
import rs.synop.threed.ThreeDOutputs.RasterizeGradsFlat;
import rs.synop.threed.ThreeDOutputs.RasterizeGradsTensor;
import rs.synop.threed.ThreeDOutputs.RasterizeOutput;
import rs.synop.threed.ThreeDOutputs.SceneRenderOutput;
import rs.synop.vision.ConvNeXtBlock;
import rs.synop.vision.FeaturePyramidNetwork;
import rs.synop.vision.LayerScale2d;
import rs.synop.vision.MbConvBlock;
import rs.synop.vision.MixupCutmixResult;
import rs.synop.vision.PatchEmbed2d;
import rs.synop.vision.SqueezeExcite2d;
import rs.synop.vision.SwinBlock;
import rs.synop.vision.Vision;
import rs.synop.vision.VisionBox4;
import rs.synop.vision.VisionLayerCatalog;
import rs.synop.vision.VisionPipeline;
import rs.synop.vision.VitBlock;

final class Stage3DomainsTest {

    // =========================================================================
    // 1. POD Struct Layout Verification (7/7 exact C99 SYNOP_STATIC_ASSERT match)
    // =========================================================================

    @Test
    void allSevenPodStructLayoutsMatchC99StaticAssertsByteForByte() {
        assertEquals(16L, NativeVision.VISION_BOX4_LAYOUT.byteSize());
        assertEquals(128L, NativeVision.VISION_LAYER_CATALOG_LAYOUT.byteSize());
        assertEquals(20L, NativeAudio.AUDIO_STFT_CONFIG_LAYOUT.byteSize());
        assertEquals(72L, NativeAudio.AUDIO_CATALOG_LAYOUT.byteSize());
        assertEquals(72L, NativeThreeD.CAMERA_INTRINSICS_LAYOUT.byteSize());
        assertEquals(20L, NativeThreeD.HASH_GRID_CONFIG_LAYOUT.byteSize());
        assertEquals(44L, NativeThreeD.THREE_D_CATALOG_LAYOUT.byteSize());
    }

    // =========================================================================
    // 2. Vision Live FFI Tests (67/67 symbols)
    // =========================================================================

    @Test
    void visionSpatialDetectionWindowOpsWorkLive() {
        // Boxes, IoU, NMS, GIoU
        VisionBox4[] b1 = new VisionBox4[] {
                new VisionBox4(0f, 0f, 10f, 10f),
                new VisionBox4(1f, 1f, 11f, 11f),
                new VisionBox4(50f, 50f, 60f, 60f)
        };
        float[] iouMat = Vision.boxIouMatrix(b1, b1).unwrap();
        assertEquals(9, iouMat.length);
        assertEquals(1.0f, iouMat[0], 1e-5f);
        assertTrue(iouMat[1] > 0.6f && iouMat[1] < 0.8f);
        assertEquals(0.0f, iouMat[2], 1e-5f);

        int[] keep = Vision.nms2d(b1, new float[] {0.9f, 0.8f, 0.7f}, 0.5f).unwrap();
        assertArrayEquals(new int[] {0, 2}, keep);

        float giou = Vision.giouLossBoxes(b1, b1).unwrap();
        assertEquals(0.0f, giou, 1e-5f);

        try (Tensor b1T = Tensor.fromF32(
                     new float[] {0f, 0f, 10f, 10f, 50f, 50f, 60f, 60f},
                     new long[] {2L, 4L}).unwrap();
             Tensor iouT = Vision.boxIouMatrixTensor(b1T, b1T).unwrap()) {
            float[] arr = iouT.toF32Array().unwrap();
            assertEquals(1.0f, arr[0], 1e-5f);
            assertEquals(0.0f, arr[1], 1e-5f);
        }

        // RoIAlign 2D & GridSample 2D
        float[] featData = new float[1 * 2 * 4 * 4];
        for (int i = 0; i < featData.length; i++) {
            featData[i] = i * 0.1f;
        }
        try (Tensor feat = Tensor.fromF32(featData, new long[] {1L, 2L, 4L, 4L}).unwrap();
             Tensor rois = Tensor.fromF32(new float[] {0f, 0f, 0f, 3f, 3f}, new long[] {1L, 5L}).unwrap();
             Tensor roiOut = Vision.roiAlign2d(feat, rois, 2, 2, 1.0f, 2, true).unwrap();
             Tensor grid = Tensor.zerosF32(new long[] {1L, 2L, 2L, 2L}).unwrap();
             Tensor gsOut = Vision.gridSample2d(
                     feat, grid, false, NativeVision.SYNOP_VISION_GRID_PAD_ZEROS, true).unwrap()) {
            assertArrayEquals(new long[] {1L, 2L, 2L, 2L}, roiOut.shape().unwrap());
            assertArrayEquals(new long[] {1L, 2L, 2L, 2L}, gsOut.shape().unwrap());
        }

        // Window partition / reverse + cyclic shift (tensor & flat)
        float[] nhwc = new float[1 * 4 * 4 * 2];
        for (int i = 0; i < nhwc.length; i++) {
            nhwc[i] = i + 1f;
        }
        float[] winFlat = Vision.windowPartition2dFlat(nhwc, 1, 4, 4, 2, 2).unwrap();
        float[] revFlat = Vision.windowReverse2dFlat(winFlat, 1, 4, 4, 2, 2).unwrap();
        assertArrayEquals(nhwc, revFlat, 1e-5f);

        float[] shiftFlat = Vision.cyclicShift2dFlat(nhwc, 1, 4, 4, 2, 1, -1).unwrap();
        assertEquals(nhwc.length, shiftFlat.length);

        try (Tensor xNhwc = Tensor.fromF32(nhwc, new long[] {1L, 4L, 4L, 2L}).unwrap();
             Tensor winT = Vision.windowPartition2dTensor(xNhwc, 2).unwrap();
             Tensor revT = Vision.windowReverse2dTensor(winT, 1, 4, 4, 2, 2).unwrap();
             Tensor shT = Vision.cyclicShift2dTensor(xNhwc, 1, 1).unwrap()) {
            assertArrayEquals(nhwc, revT.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new long[] {1L, 4L, 4L, 2L}, shT.shape().unwrap());
        }
    }

    @Test
    void visionTransformsAndPipelineWorkLive() {
        float[] img = new float[2 * 3 * 8 * 8];
        for (int i = 0; i < img.length; i++) {
            img[i] = (i % 17) / 17.0f;
        }
        float[] mean = new float[] {0.5f, 0.5f, 0.5f};
        float[] std = new float[] {0.25f, 0.25f, 0.25f};

        try (Tensor x = Tensor.fromF32(img, new long[] {2L, 3L, 8L, 8L}).unwrap();
             Tensor flip1 = Vision.flipNchwTensor(x, false).unwrap();
             Tensor norm1 = Vision.normalizeNchwTensor(x, mean, std).unwrap();
             Tensor hf = Vision.horizontalFlipNchw(x).unwrap();
             Tensor vf = Vision.verticalFlipNchw(x).unwrap();
             Tensor rhf = Vision.randomHorizontalFlipNchw(x, 0.5f, 11L).unwrap();
             Tensor rvf = Vision.randomVerticalFlipNchw(x, 0.5f, 12L).unwrap();
             Tensor padded = Vision.padNchw(x, 1, 1, 2, 2, NativeVision.SYNOP_VISION_PAD_CONSTANT, 0f).unwrap();
             Tensor cc = Vision.centerCropNchw(x, 4, 4).unwrap();
             Tensor rc = Vision.randomCropNchw(x, 4, 4, 13L).unwrap();
             Tensor rrc = Vision.randomResizedCropNchw(x, 6, 6, 0.5f, 1.0f, 14L).unwrap();
             Tensor cj = Vision.colorJitterNchw(x, 0.2f, 0.2f, 0.2f, 0.1f, 15L).unwrap();
             Tensor re = Vision.randomErasingNchw(x, 1.0f, 0.05f, 0.2f, 0f, 16L).unwrap();
             Tensor ni = Vision.normalizeImageNchw(x, mean, std).unwrap();
             MixupCutmixResult mix = Vision.mixupCutmixBatch(x, new int[] {0, 1}, 4, false, 17L).unwrap()) {

            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, flip1.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, norm1.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, hf.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, vf.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, rhf.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, rvf.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 10L, 12L}, padded.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 4L, 4L}, cc.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 4L, 4L}, rc.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 6L, 6L}, rrc.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, cj.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, re.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, ni.shape().unwrap());
            assertArrayEquals(new long[] {2L, 3L, 8L, 8L}, mix.images().shape().unwrap());
            assertArrayEquals(new long[] {2L, 4L}, mix.labels().shape().unwrap());
            assertTrue(mix.lam() >= 0f && mix.lam() <= 1f);

            try (VisionPipeline pipe = VisionPipeline.create().unwrap()) {
                assertTrue(pipe.isValid());
                pipe.addHorizontalFlip().unwrap();
                pipe.addVerticalFlip().unwrap();
                pipe.addRandomHorizontalFlip(0.5f).unwrap();
                pipe.addRandomVerticalFlip(0.5f).unwrap();
                pipe.addPad(1, 1, 1, 1, NativeVision.SYNOP_VISION_PAD_REFLECT, 0f).unwrap();
                pipe.addCenterCrop(8, 8).unwrap();
                pipe.addRandomCrop(6, 6).unwrap();
                pipe.addRandomResizedCrop(4, 4, 0.5f, 1.0f).unwrap();
                pipe.addColorJitter(0.1f, 0.1f, 0.1f, 0.05f).unwrap();
                pipe.addRandomErasing(0.5f, 0.02f, 0.1f, 0f).unwrap();
                pipe.addNormalize(mean, std).unwrap();
                assertEquals(11L, pipe.numOps().unwrap());
                try (Tensor out = pipe.apply(x, 42L).unwrap()) {
                    assertArrayEquals(new long[] {2L, 3L, 4L, 4L}, out.shape().unwrap());
                }
            }
        }
    }

    @Test
    void visionBackboneBlocksAndCatalogWorkLive() {
        try (Tensor nchw = Tensor.onesF32(new long[] {1L, 8L, 4L, 4L}).unwrap();
             Tensor tokens = Tensor.onesF32(new long[] {1L, 16L, 8L}).unwrap();
             LayerScale2d ls = LayerScale2d.create(8, 0.5f).unwrap();
             SqueezeExcite2d se = SqueezeExcite2d.create(8, 0.25f, 1L).unwrap();
             MbConvBlock mb = MbConvBlock.create(8, 8, 2, 3, 1, 0.25f, 2L).unwrap();
             ConvNeXtBlock cnx = ConvNeXtBlock.create(8, 4, 4, 3, 2, 1e-3f, 3L).unwrap();
             SwinBlock swin = SwinBlock.create(8, 2, 2, 1, 2, 4L).unwrap();
             PatchEmbed2d pe = PatchEmbed2d.create(3, 8, 2, 5L).unwrap();
             VitBlock vit = VitBlock.create(8, 2, 2, 1e-2f, 6L).unwrap();
             FeaturePyramidNetwork fpn = FeaturePyramidNetwork.create(new int[] {4, 8}, 6, 7L).unwrap();
             Tensor img3 = Tensor.onesF32(new long[] {1L, 3L, 4L, 4L}).unwrap();
             Tensor c2 = Tensor.onesF32(new long[] {1L, 4L, 4L, 4L}).unwrap();
             Tensor c3 = Tensor.onesF32(new long[] {1L, 8L, 2L, 2L}).unwrap()) {

            assertTrue(ls.isValid() && se.isValid() && mb.isValid() && cnx.isValid()
                    && swin.isValid() && pe.isValid() && vit.isValid() && fpn.isValid());

            try (Tensor lsN = ls.forwardNchw(nchw).unwrap();
                 Tensor lsL = ls.forwardLastDim(tokens).unwrap();
                 Tensor seO = se.forward(nchw).unwrap();
                 Tensor mbO = mb.forward(nchw).unwrap();
                 Tensor cnxO = cnx.forward(nchw).unwrap();
                 Tensor swinO = swin.forwardNhwc(tokens, 1, 4, 4).unwrap();
                 Tensor peO = pe.forward(img3).unwrap();
                 Tensor vitO = vit.forward(tokens).unwrap()) {
                assertArrayEquals(new long[] {1L, 8L, 4L, 4L}, lsN.shape().unwrap());
                assertArrayEquals(new long[] {1L, 16L, 8L}, lsL.shape().unwrap());
                assertArrayEquals(new long[] {1L, 8L, 4L, 4L}, seO.shape().unwrap());
                assertArrayEquals(new long[] {1L, 8L, 4L, 4L}, mbO.shape().unwrap());
                assertArrayEquals(new long[] {1L, 8L, 4L, 4L}, cnxO.shape().unwrap());
                assertArrayEquals(new long[] {1L, 4L, 4L, 8L}, swinO.shape().unwrap());
                assertArrayEquals(new long[] {1L, 4L, 8L}, peO.shape().unwrap());
                assertArrayEquals(new long[] {1L, 16L, 8L}, vitO.shape().unwrap());
            }

            List<Tensor> pyr = fpn.forwardPyramid(c2, c3).unwrap();
            assertEquals(2, pyr.size());
            try {
                assertArrayEquals(new long[] {1L, 6L, 4L, 4L}, pyr.get(0).shape().unwrap());
                assertArrayEquals(new long[] {1L, 6L, 2L, 2L}, pyr.get(1).shape().unwrap());
            } finally {
                for (Tensor t : pyr) {
                    t.close();
                }
            }
        }

        VisionLayerCatalog cat = Vision.layerCatalog().unwrap();
        assertEquals(43, cat.pubUseSymbolCount());
        assertTrue(cat.blockCount() >= 8);
        assertTrue(cat.convnextBlockBytes() > 0);
        assertTrue(cat.visionPipelineBytes() > 0);
    }

    // =========================================================================
    // 3. Audio Live FFI Tests (75/75 symbols)
    // =========================================================================

    @Test
    void audioSpectralAndWaveformDspWorkLive() {
        float[] sig = new float[512];
        for (int i = 0; i < sig.length; i++) {
            sig[i] = (float) Math.sin(2.0 * Math.PI * 440.0 * i / 16000.0);
        }

        // STFT / iSTFT basic
        ComplexSpectrogram spec = Audio.stft(sig, 64, 16, NativeAudio.SYNOP_AUDIO_WINDOW_HANN).unwrap();
        assertTrue(spec.numFrames() > 0 && spec.numBins() == 33);
        float[] recon = Audio.istft(
                spec.real(), spec.imag(), spec.numFrames(), 64, 16, NativeAudio.SYNOP_AUDIO_WINDOW_HANN).unwrap();
        assertTrue(recon.length > 0);

        // STFT Ex / iSTFT Ex + Batch
        StftConfig cfg = StftConfig.defaultHann(64, 16);
        ComplexSpectrogram specEx = Audio.stftEx(sig, cfg).unwrap();
        float[] reconEx = Audio.istftEx(specEx.real(), specEx.imag(), specEx.numFrames(), cfg, true, sig.length).unwrap();
        assertEquals(sig.length, reconEx.length);

        float[] batchSig = new float[sig.length * 2];
        System.arraycopy(sig, 0, batchSig, 0, sig.length);
        System.arraycopy(sig, 0, batchSig, sig.length, sig.length);
        ComplexSpectrogram batchSpec = Audio.stftBatch(batchSig, 2, sig.length, cfg).unwrap();
        float[] batchRecon = Audio.istftBatch(
                batchSpec.real(), batchSpec.imag(), 2, batchSpec.numFrames(), cfg, true, sig.length).unwrap();
        assertEquals(batchSig.length, batchRecon.length);

        // Mel filterbanks, log-mel, amplitude_to_db, DCT-II, MFCC, deltas
        float[] fbEx = Audio.melFilterbankEx(16000f, 64, 16, 0f, 8000f, NativeAudio.SYNOP_AUDIO_MEL_SLANEY, true).unwrap();
        assertEquals(16 * 33, fbEx.length);
        float[] fbMat = Audio.melFilterbankMatrix(16000.0, 64, 16, 0.0, 8000.0).unwrap();
        assertEquals(16 * 33, fbMat.length);

        try (Tensor logMel = Audio.logMelSpectrogram(sig, 16000.0, 64, 16, 16, 1e-6f).unwrap()) {
            assertEquals(2L, logMel.rank().unwrap());
            assertTrue(logMel.numel().unwrap() > 0L);
        }

        float[] db = Audio.amplitudeToDb(new float[] {1.0f, 0.1f, 0.01f}, NativeAudio.SYNOP_AUDIO_DB_POWER, 1e-10f, true, 80f).unwrap();
        assertEquals(3, db.length);
        assertEquals(0.0f, db[0], 1e-4f);

        float[] dct = Audio.dctIiMatrix(13, 16).unwrap();
        assertEquals(13 * 16, dct.length);

        MfccOutput mfccOut = Audio.mfcc(
                sig, 16000f, 64, 16, 16, 13, 0f, 8000f, NativeAudio.SYNOP_AUDIO_MEL_HTK, true, 80f).unwrap();
        assertTrue(mfccOut.numFrames() > 0 && mfccOut.data().length == mfccOut.numFrames() * 13);

        float[] deltas = Audio.computeDeltas(mfccOut.data(), mfccOut.numFrames(), 13, 5).unwrap();
        assertEquals(mfccOut.data().length, deltas.length);

        // Griffin-Lim, Resample, Preemphasis, MuLaw, SpecAugment, CMVN, PitchShift, TimeStretch
        float[] mag = new float[spec.real().length];
        for (int i = 0; i < mag.length; i++) {
            mag[i] = (float) Math.hypot(spec.real()[i], spec.imag()[i]);
        }
        float[] gl = Audio.griffinLim(mag, spec.numFrames(), 64, 16, 2, 0.9f, 7L).unwrap();
        assertTrue(gl.length > 0);

        float[] resamp = Audio.resampleSinc(sig, 16000, 8000, 6, 0.99f, 14.769656f).unwrap();
        assertTrue(resamp.length > 200 && resamp.length < 300);

        float[] pre = Audio.preemphasis(sig, 0.97f).unwrap();
        assertEquals(sig.length, pre.length);

        int[] muCodes = Audio.muLawEncode(sig, 256).unwrap();
        float[] muDec = Audio.muLawDecode(muCodes, 256).unwrap();
        assertEquals(sig.length, muDec.length);

        float[] sa = Audio.specAugment(mag, spec.numFrames(), spec.numBins(), 4, 1, 4, 1, 0f, 9L).unwrap();
        assertEquals(mag.length, sa.length);
        float[] saBatch = Audio.specAugmentBatch(mag, 1, spec.numFrames(), spec.numBins(), 2, 4, 1, 4, 1, 0f, 10L).unwrap();
        assertEquals(mag.length, saBatch.length);

        float[] cmvn = Audio.cmvnNormalize(mfccOut.data(), 1, mfccOut.numFrames(), 13, true, 1e-5f).unwrap();
        assertEquals(mfccOut.data().length, cmvn.length);

        float[] pitched = Audio.pitchShiftWaveform(sig, 16000, 2.0f, cfg).unwrap();
        assertTrue(pitched.length > 0);

        ComplexSpectrogram stretched = Audio.timeStretchComplex(
                spec.real(), spec.imag(), spec.numFrames(), spec.numBins(), 16, 1.25f).unwrap();
        assertTrue(stretched.numFrames() > 0 && stretched.real().length > 0);

        // RNN-T loss fwd/bwd: logits [B=1, T=3, U+1=3, V=4]
        try (Tensor logits = Tensor.zerosF32(new long[] {1L, 3L, 3L, 4L}).unwrap();
             RnntLossOutput rnntLoss = Audio.rnntLossFwdBwd(
                     logits, new int[] {1, 2}, new int[] {3}, new int[] {2}, 0).unwrap()) {
            assertTrue(Float.isFinite(rnntLoss.loss()) && rnntLoss.loss() > 0f);
            assertArrayEquals(new long[] {1L, 3L, 3L, 4L}, rnntLoss.grad().shape().unwrap());
        }
    }

    @Test
    void audioFrontendsModelsAndCatalogWorkLive() {
        float[] sig = new float[640];
        for (int i = 0; i < sig.length; i++) {
            sig[i] = (float) Math.sin(2.0 * Math.PI * 220.0 * i / 16000.0);
        }
        StftConfig cfg = StftConfig.defaultHann(64, 16);

        try (LogMelFrontend lmf = LogMelFrontend.create(16000.0, 64, 16, 16, 1e-6f).unwrap();
             LogMelFrontend whisper = LogMelFrontend.whisperDefault().unwrap();
             MfccFrontend mfccFe = MfccFrontend.speech16k().unwrap();
             SpectrogramController specCtrl = SpectrogramController.create(cfg, 2.0f).unwrap();
             SpecAugmentTransform specAug = SpecAugmentTransform.create(4, 1, 4, 1, 0f).unwrap();
             GriffinLimVocoder vocoder = GriffinLimVocoder.create(64, 16, 2, 0.5f).unwrap();
             SincResampler resampler = SincResampler.create(16000, 8000).unwrap();
             MuLawCodec muLaw = MuLawCodec.create(256).unwrap();
             CmvnTransform cmvn = CmvnTransform.create(true, 1e-5f).unwrap();
             PitchShiftTransform pitchShift = PitchShiftTransform.create(16000, cfg).unwrap();
             TimeStretchTransform timeStretch = TimeStretchTransform.create(16).unwrap()) {

            assertTrue(lmf.isValid() && whisper.isValid() && mfccFe.isValid() && specCtrl.isValid()
                    && specAug.isValid() && vocoder.isValid() && resampler.isValid() && muLaw.isValid()
                    && cmvn.isValid() && pitchShift.isValid() && timeStretch.isValid());

            try (Tensor lm = lmf.extract(sig).unwrap();
                 Tensor wl = whisper.extract(sig).unwrap();
                 Tensor mf = mfccFe.extract(sig).unwrap();
                 Tensor sb = specCtrl.batch(sig, 1, sig.length).unwrap();
                 Tensor saOut = specAug.apply(lm, 1L).unwrap();
                 Tensor cmvnIn = Tensor.onesF32(new long[] {1L, 4L, 8L}).unwrap();
                 Tensor cmvnOut = cmvn.apply(cmvnIn).unwrap()) {
                assertTrue(lm.numel().unwrap() > 0L);
                assertTrue(wl.numel().unwrap() > 0L);
                assertTrue(mfccFe.outDim().unwrap() > 0);
                assertTrue(mf.numel().unwrap() > 0L);
                assertTrue(sb.numel().unwrap() > 0L);
                assertEquals(lm.numel().unwrap(), saOut.numel().unwrap());
                assertEquals(cmvnIn.numel().unwrap(), cmvnOut.numel().unwrap());
            }

            ComplexSpectrogram cs = Audio.stft(sig, 64, 16, NativeAudio.SYNOP_AUDIO_WINDOW_HANN).unwrap();
            float[] mag = new float[cs.real().length];
            for (int i = 0; i < mag.length; i++) {
                mag[i] = (float) Math.hypot(cs.real()[i], cs.imag()[i]);
            }
            assertTrue(vocoder.synthesize(mag, cs.numFrames(), 5L).unwrap().length > 0);
            assertTrue(resampler.resample(sig).unwrap().length > 0);
            int[] enc = muLaw.encode(sig).unwrap();
            assertEquals(sig.length, muLaw.decode(enc).unwrap().length);
            assertTrue(pitchShift.shift(sig, 1.0f).unwrap().length > 0);
            assertTrue(timeStretch.stretch(cs.real(), cs.imag(), cs.numFrames(), cs.numBins(), 1.1f).unwrap().numFrames() > 0);
        }

        // Speech & Audio Codec Models: Conformer, RNN-T, RVQ, FSQ
        try (ConformerBlock conf = ConformerBlock.create(8, 2, 16, 3, 1L).unwrap();
             RnntModel rnnt = RnntModel.create(8, 8, 6, 0, 2L).unwrap();
             ResidualVectorQuantizer rvq = ResidualVectorQuantizer.create(2, 8, 4, 0.99f, 3L).unwrap();
             FiniteScalarQuantizer fsq = FiniteScalarQuantizer.create(new int[] {3, 3, 3}).unwrap();
             Tensor seqX = Tensor.onesF32(new long[] {4L, 8L}).unwrap();
             Tensor rvqX = Tensor.onesF32(new long[] {4L, 4L}).unwrap();
             Tensor fsqZ = Tensor.onesF32(new long[] {4L, 3L}).unwrap()) {

            assertTrue(conf.isValid() && rnnt.isValid() && rvq.isValid() && fsq.isValid());

            try (Tensor confOut = conf.forward(seqX).unwrap();
                 Tensor joint = rnnt.forwardJoint(seqX, new int[] {0, 1, 2}, 1, 3).unwrap()) {
                assertArrayEquals(new long[] {4L, 8L}, confOut.shape().unwrap());
                assertArrayEquals(new long[] {1L, 4L, 3L, 6L}, joint.shape().unwrap());
            }
            int[] decoded = rnnt.greedyDecode(seqX, 2).unwrap();
            assertNotNull(decoded);

            assertEquals(2, rvq.numQuantizers().unwrap());
            try (RvqQuantizeOutput rOut = rvq.quantize(rvqX, true).unwrap();
                 Tensor rDec = rvq.decodeCodes(rOut.codesFlat(), rOut.numQuantizers(), rOut.numTokens()).unwrap()) {
                assertEquals(2, rOut.numQuantizers());
                assertEquals(4, rOut.numTokens());
                assertEquals(8, rOut.codesFlat().length);
                assertTrue(Float.isFinite(rOut.commitmentLoss()));
                assertArrayEquals(new long[] {4L, 4L}, rDec.shape().unwrap());
            }

            assertEquals(27L, fsq.codebookSize().unwrap());
            try (FsqQuantizeOutput fOut = fsq.quantize(fsqZ).unwrap();
                 Tensor fDec = fsq.decodeCodes(fOut.codes()).unwrap()) {
                assertEquals(4, fOut.codes().length);
                assertArrayEquals(new long[] {4L, 3L}, fDec.shape().unwrap());
            }
        }

        AudioCatalog cat = Audio.catalog().unwrap();
        assertEquals(42, cat.pubUseSymbolCount());
        assertEquals(24, cat.dspFnCount());
        assertTrue(cat.conformerBlockBytes() > 0);
        assertTrue(cat.rvqBytes() > 0);
    }

    // =========================================================================
    // 4. ThreeD Live FFI Tests (36/36 symbols)
    // =========================================================================

    @Test
    void threeDGaussianSplattingNerfHashGridPointNet2AndCatalogWorkLive() {
        // 1. CameraIntrinsics & HashGridConfig POD Helpers
        CameraIntrinsics cam = CameraIntrinsics.identity(8, 8, 8.0f).unwrap();
        assertEquals(8, cam.width());
        assertEquals(8, cam.height());
        assertEquals(8.0f, cam.fx(), 1e-5f);

        HashGridConfig defaultCfg = HashGridConfig.defaultConfig().unwrap();
        assertTrue(defaultCfg.numLevels() > 0);
        assertEquals(defaultCfg.numLevels() * defaultCfg.featDim(), defaultCfg.outDim().unwrap());
        int[] levelRes = defaultCfg.levelResolutions().unwrap();
        assertEquals(defaultCfg.numLevels(), levelRes.length);

        // 2. 3DGS Projection, ProjectedSplatSet, Rasterize Fwd/Bwd (Tensor + Flat), Scene
        float[] bg = new float[] {0f, 0f, 0f};
        try (ProjectedSplatSet proj = ThreeD.gaussianProjectSplats(
                     new float[] {0f, 0f, 3f, 0.2f, -0.2f, 4f},
                     new float[] {-1f, -1f, -1f, -1f, -1f, -1f},
                     new float[] {1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f},
                     new float[] {0.5f, 0.2f, 0.1f, 0.1f, 0.6f, 0.3f},
                     new float[] {1.0f, 0.8f},
                     2,
                     cam).unwrap()) {
            assertTrue(proj.isValid());
            long cnt = proj.count().unwrap();
            assertEquals(2L, cnt);
            int[] idx = proj.copyIndices().unwrap();
            float[] m2d = proj.copyMeans2d().unwrap();
            float[] con = proj.copyConics().unwrap();
            float[] col = proj.copyColors().unwrap();
            float[] opa = proj.copyOpacities().unwrap();
            float[] dep = proj.copyDepths().unwrap();
            assertEquals(2, idx.length);
            assertEquals(4, m2d.length);
            assertEquals(6, con.length);
            assertEquals(6, col.length);
            assertEquals(2, opa.length);
            assertEquals(2, dep.length);

            try (Tensor m2dT = Tensor.fromF32(m2d, new long[] {2L, 2L}).unwrap();
                 Tensor conT = Tensor.fromF32(con, new long[] {2L, 3L}).unwrap();
                 Tensor colT = Tensor.fromF32(col, new long[] {2L, 3L}).unwrap();
                 Tensor opaT = Tensor.fromF32(opa, new long[] {2L}).unwrap();
                 RasterizeOutput rast = ThreeD.gaussianSplatRasterizeFwd(m2dT, conT, colT, opaT, 8, 8, bg).unwrap();
                 Tensor dImgT = Tensor.onesF32(new long[] {8L, 8L, 3L}).unwrap();
                 RasterizeGradsTensor gradsT = ThreeD.gaussianSplatRasterizeBwdTensor(
                         dImgT, m2dT, conT, colT, opaT, 8, 8, bg).unwrap()) {
                assertArrayEquals(new long[] {8L, 8L, 3L}, rast.image().shape().unwrap());
                assertArrayEquals(new long[] {8L, 8L}, rast.transmittance().shape().unwrap());
                assertEquals(4L, gradsT.dMeans2d().numel().unwrap());
                assertEquals(6L, gradsT.dConics().numel().unwrap());
                assertEquals(6L, gradsT.dColors().numel().unwrap());
                assertEquals(2L, gradsT.dOpacities().numel().unwrap());
            }

            float[] dImgFlat = new float[8 * 8 * 3];
            java.util.Arrays.fill(dImgFlat, 1.0f);
            RasterizeGradsFlat gradsF = ThreeD.gaussianSplatRasterizeBwdFlat(
                    dImgFlat, m2d, con, col, opa, 2, 8, 8, bg).unwrap();
            assertEquals(4, gradsF.dMeans2d().length);
            assertEquals(2, gradsF.dOpacities().length);
        }

        try (GaussianSplat3dScene scene = GaussianSplat3dScene.create(8, 42L).unwrap()) {
            assertTrue(scene.isValid());
            assertEquals(8L, scene.numGaussians().unwrap());
            try (SceneRenderOutput render = scene.renderCamera(cam, bg).unwrap()) {
                assertArrayEquals(new long[] {8L, 8L, 3L}, render.image().shape().unwrap());
                assertArrayEquals(new long[] {8L, 8L}, render.transmittance().shape().unwrap());
                assertTrue(render.projected().count().unwrap() >= 0L);
            }
            float[] gradNorms = new float[] {0.5f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
            DensifyPruneStats dp = scene.densifyAndPrune(gradNorms, 0.2f, 0.001f).unwrap();
            assertTrue(dp.added() >= 0L && dp.pruned() >= 0L);
        }

        // 3. Instant-NGP HashGrid & NeRF Volume Rendering
        HashGridConfig smallCfg = new HashGridConfig(2, 64, 2, 4, 2.0f);
        try (Tensor coords = Tensor.fromF32(
                     new float[] {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.2f, 0.7f, 0.3f},
                     new long[] {4L, 3L}).unwrap();
             Tensor table = Tensor.onesF32(new long[] {2L * 64L, 2L}).unwrap();
             Tensor enc = ThreeD.hashGridEncodeFwd(coords, table, smallCfg).unwrap();
             Tensor dOut = Tensor.onesF32(new long[] {4L, 4L}).unwrap();
             Tensor dTable = ThreeD.hashGridEncodeBwd(coords, dOut, smallCfg).unwrap()) {
            assertArrayEquals(new long[] {4L, 4L}, enc.shape().unwrap());
            assertEquals(2L * 64L * 2L, dTable.numel().unwrap());
        }

        float[] sigmas = new float[] {0.5f, 0.8f, 0.3f, 0.6f};
        float[] rgbs = new float[] {0.2f, 0.4f, 0.6f, 0.8f, 0.5f, 0.2f, 0.1f, 0.9f, 0.3f, 0.7f, 0.2f, 0.5f};
        float[] deltas = new float[] {0.5f, 0.5f, 0.5f, 0.5f};
        float[] zVals = new float[] {1.0f, 1.5f, 1.0f, 1.5f};
        float[] dRgb = new float[] {1f, 1f, 1f, 1f, 1f, 1f};

        NerfRenderOutputFlat nerfFlat = ThreeD.nerfVolumeRenderFwdFlat(sigmas, rgbs, deltas, zVals, 2, 2, bg).unwrap();
        assertEquals(6, nerfFlat.rgb().length);
        assertEquals(2, nerfFlat.depth().length);
        NerfRenderGradsFlat nerfGradsF = ThreeD.nerfVolumeRenderBwdFlat(dRgb, sigmas, rgbs, deltas, 2, 2, bg).unwrap();
        assertEquals(4, nerfGradsF.dSigmas().length);
        assertEquals(12, nerfGradsF.dRgbs().length);

        try (Tensor sigT = Tensor.fromF32(sigmas, new long[] {2L, 2L}).unwrap();
             Tensor rgbT = Tensor.fromF32(rgbs, new long[] {2L, 2L, 3L}).unwrap();
             Tensor delT = Tensor.fromF32(deltas, new long[] {2L, 2L}).unwrap();
             Tensor zT = Tensor.fromF32(zVals, new long[] {2L, 2L}).unwrap();
             Tensor dRgbT = Tensor.fromF32(dRgb, new long[] {2L, 3L}).unwrap();
             NerfRenderOutputTensor nerfT = ThreeD.nerfVolumeRenderFwdTensor(sigT, rgbT, delT, zT, 2, 2, bg).unwrap();
             NerfRenderGradsTensor nerfGradsT = ThreeD.nerfVolumeRenderBwdTensor(dRgbT, sigT, rgbT, delT, 2, 2, bg).unwrap()) {
            assertArrayEquals(new long[] {2L, 3L}, nerfT.rgb().shape().unwrap());
            assertEquals(4L, nerfGradsT.dSigmas().numel().unwrap());
            assertEquals(12L, nerfGradsT.dRgbs().numel().unwrap());
        }

        try (InstantNgpNerfModel nerf = InstantNgpNerfModel.create(smallCfg, 16, 77L).unwrap();
             Tensor rayCoords = Tensor.fromF32(
                     new float[] {0.1f, 0.2f, 0.3f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.6f, 0.7f, 0.8f},
                     new long[] {4L, 3L}).unwrap()) {
            assertTrue(nerf.isValid());
            NerfQueryPointsOutput q = nerf.queryPoints(rayCoords).unwrap();
            assertEquals(4, q.sigmas().length);
            assertEquals(12, q.rgbs().length);
            try (NerfRaysRenderOutput rr = nerf.renderRays(rayCoords, deltas, zVals, 2, 2, bg).unwrap()) {
                assertArrayEquals(new long[] {2L, 3L}, rr.rgb().shape().unwrap());
                assertArrayEquals(new long[] {2L}, rr.depth().shape().unwrap());
                assertArrayEquals(new long[] {2L}, rr.acc().shape().unwrap());
            }
        }

        // 4. PointNet++ Set Abstraction
        float[] pts = new float[16 * 3];
        for (int i = 0; i < 16; i++) {
            pts[i * 3] = (i % 4) * 0.25f;
            pts[i * 3 + 1] = ((i / 4) % 4) * 0.25f;
            pts[i * 3 + 2] = i * 0.05f;
        }
        try (PointNet2SetAbstraction pn2 = PointNet2SetAbstraction.create(4, 0.6f, 8, 3, 0, 16, 8, 99L).unwrap();
             Tensor ptCoords = Tensor.fromF32(pts, new long[] {16L, 3L}).unwrap();
             PointNet2Output pnOut = pn2.forward(ptCoords, null).unwrap()) {
            assertTrue(pn2.isValid());
            assertEquals(4L, pn2.numCentroids().unwrap());
            assertEquals(4, pnOut.centroidIndices().length);
            assertArrayEquals(new long[] {4L, 3L}, pnOut.centroidCoords().shape().unwrap());
            assertArrayEquals(new long[] {4L, 8L}, pnOut.pooledFeatures().shape().unwrap());
        }

        // 5. ThreeD Catalog
        ThreeDCatalog cat = ThreeD.catalog().unwrap();
        assertEquals(13, cat.pubUseSymbolCount());
        assertTrue(cat.opFnCount() > 0);
        assertTrue(cat.gs3dSceneBytes() > 0);
        assertFalse(cat.defaultHashGridOutDim() <= 0);
    }
}
