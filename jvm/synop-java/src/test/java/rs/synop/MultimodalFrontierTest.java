package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import rs.synop.compute.Compute;
import rs.synop.compute.ComputeOutputs.FastDctEncodeOutput;
import rs.synop.compute.ComputeOutputs.SdpaOutput;
import rs.synop.compute.ComputeOutputs.SparseAttnOutput;
import rs.synop.compute.ComputeOutputs.TdtDecodeOutput;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeRl;
import rs.synop.nn.Nn;
import rs.synop.rl.Rl;
import rs.synop.rl.RlEnums.KlEstimator;
import rs.synop.rl.RlStructs.FqlConfig;
import rs.synop.rl.RlStructs.FqlStepOutput;
import rs.synop.rl.RlStructs.GrpoGuardConfig;
import rs.synop.rl.RlStructs.GrpoGuardOutput;
import rs.synop.rl.RlStructs.MeanFlowStepOutput;
import rs.synop.rl.RlStructs.ReinFlowConfig;
import rs.synop.rl.RlStructs.ReinFlowStepOutput;
import rs.synop.rl.RlStructs.ShortcutScfmStepOutput;
import rs.synop.safety.SynopStatus;

final class MultimodalFrontierTest {

    private static float[] pseudoVec(int len, long seed) {
        long s = seed * 6364136223846793005L + 1L;
        float[] out = new float[len];
        for (int i = 0; i < len; i++) {
            s = s * 6364136223846793005L + 1442695040888963407L;
            float u = (float) (s >>> 33) / (float) (1L << 31);
            out[i] = (u - 0.5f) * 2.0f;
        }
        return out;
    }

    @Test
    void eightNewRlPodLayoutsMatchC99StaticAssertsAnd8ByteAlignment() {
        assertEquals(64L, NativeRl.MEAN_FLOW_RESULT_LAYOUT.byteSize());
        assertEquals(8L, NativeRl.MEAN_FLOW_RESULT_LAYOUT.byteAlignment());

        assertEquals(48L, NativeRl.SHORTCUT_SCFM_RESULT_LAYOUT.byteSize());
        assertEquals(8L, NativeRl.SHORTCUT_SCFM_RESULT_LAYOUT.byteAlignment());

        assertEquals(40L, NativeRl.GRPO_GUARD_CONFIG_LAYOUT.byteSize());
        assertEquals(8L, NativeRl.GRPO_GUARD_CONFIG_LAYOUT.byteAlignment());

        assertEquals(32L, NativeRl.GRPO_GUARD_RESULT_LAYOUT.byteSize());
        assertEquals(8L, NativeRl.GRPO_GUARD_RESULT_LAYOUT.byteAlignment());

        assertEquals(56L, NativeRl.REINFLOW_CONFIG_LAYOUT.byteSize());
        assertEquals(8L, NativeRl.REINFLOW_CONFIG_LAYOUT.byteAlignment());

        assertEquals(64L, NativeRl.REINFLOW_RESULT_LAYOUT.byteSize());
        assertEquals(8L, NativeRl.REINFLOW_RESULT_LAYOUT.byteAlignment());

        assertEquals(40L, NativeRl.FQL_CONFIG_LAYOUT.byteSize());
        assertEquals(8L, NativeRl.FQL_CONFIG_LAYOUT.byteAlignment());

        assertEquals(64L, NativeRl.FQL_RESULT_LAYOUT.byteSize());
        assertEquals(8L, NativeRl.FQL_RESULT_LAYOUT.byteAlignment());
    }

    @Test
    void radialSvg2AndSageAttentionLiveNumericalCorrectness() {
        int b = 1, hq = 4, hkv = 2, frames = 4, sp = 4, d = 8;
        int n = frames * sp;
        float[] qv = pseudoVec(b * hq * n * d, 11L);
        float[] kv = pseudoVec(b * hkv * n * d, 22L);
        float[] vv = pseudoVec(b * hkv * n * d, 33L);

        try (Tensor q = Tensor.fromF32Finite(qv, new long[] {b, hq, n, d}).unwrap();
             Tensor k = Tensor.fromF32Finite(kv, new long[] {b, hkv, n, d}).unwrap();
             Tensor v = Tensor.fromF32Finite(vv, new long[] {b, hkv, n, d}).unwrap();
             SdpaOutput sdpa = Compute.sdpa(q, k, v, false).unwrap()) {
            float[] sdpaVals = sdpa.output().toF32Array().unwrap();

            // 1. Radial spatiotemporal attention
            try (SparseAttnOutput radDense =
                         Compute.radialSpatiotemporalAttn(q, k, v, 1L, n, n, false).unwrap()) {
                assertEquals(1.0f, radDense.density(), 1e-6f);
                float[] radVals = radDense.output().toF32Array().unwrap();
                assertArrayEquals(sdpaVals, radVals, 1e-5f);
            }
            try (SparseAttnOutput radSparse =
                         Compute.radialSpatiotemporalAttn(q, k, v, frames, sp, 2L, true).unwrap()) {
                assertTrue(radSparse.density() > 0.0f && radSparse.density() < 1.0f);
                for (float val : radSparse.output().toF32Array().unwrap()) {
                    assertTrue(Float.isFinite(val));
                }
            }
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Compute.radialSpatiotemporalAttn(null, k, v, 1L, n, n, false).error().status());

            // 2. SVG2 semantic block-sparse attention
            try (SparseAttnOutput svgDense =
                         Compute.svg2SemanticBlockSparseAttn(q, k, v, 4L, 4L, 3L, false).unwrap()) {
                assertEquals(1.0f, svgDense.density(), 1e-6f);
                assertArrayEquals(sdpaVals, svgDense.output().toF32Array().unwrap(), 1e-5f);
            }
            try (SparseAttnOutput svgSparse =
                         Compute.svg2SemanticBlockSparseAttn(q, k, v, 4L, 2L, 3L, false).unwrap()) {
                assertTrue(svgSparse.density() > 0.0f && svgSparse.density() < 1.0f);
                for (float val : svgSparse.output().toF32Array().unwrap()) {
                    assertTrue(Float.isFinite(val));
                }
            }
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Compute.svg2SemanticBlockSparseAttn(q, null, v, 4L, 2L, 3L, false).error().status());

            // 3. SageAttention smooth-quantized attention
            try (Tensor sageOut = Compute.sageSmoothQuantAttn(q, k, v, 4L, false).unwrap()) {
                float[] sageVals = sageOut.toF32Array().unwrap();
                float maxErr = 0.0f;
                for (int i = 0; i < sdpaVals.length; i++) {
                    float err = Math.abs(sageVals[i] - sdpaVals[i]);
                    if (err > maxErr) {
                        maxErr = err;
                    }
                }
                assertTrue(maxErr < 0.05f, "SageAttention maxErr=" + maxErr);
            }
            try (Tensor sageCausal = Compute.sageSmoothQuantAttn(q, k, v, 4L, true).unwrap()) {
                for (float val : sageCausal.toF32Array().unwrap()) {
                    assertTrue(Float.isFinite(val));
                }
            }
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Compute.sageSmoothQuantAttn(q, k, null, 4L, false).error().status());
        }
    }

    @Test
    void tdtLossDecodeAndFastDctActionCodecLiveCorrectness() {
        // 4. TDT transducer forward loss: B=1, T=4, U+1=3, V=4, D_dur=3
        float[] tokData = new float[4 * 3 * 4];
        Arrays.fill(tokData, 0.1f);
        float[] durData = new float[4 * 3 * 3];
        Arrays.fill(durData, 0.2f);
        long[] durs = new long[] {0L, 1L, 2L};

        try (Tensor tokH = Tensor.fromF32Finite(tokData, new long[] {1L, 4L, 3L, 4L}).unwrap();
             Tensor durH = Tensor.fromF32Finite(durData, new long[] {1L, 4L, 3L, 3L}).unwrap()) {
            float loss = Compute.tdtTransducerForwardLoss(
                    tokH, durH, new int[] {1, 2}, new long[] {2L}, new long[] {4L}, durs, 0).unwrap();
            assertTrue(Float.isFinite(loss) && loss > 0.0f);

            assertEquals(
                    SynopStatus.ERR_INVALID_ARG,
                    Compute.tdtTransducerForwardLoss(
                            tokH, durH, new int[] {1, 2}, new long[] {1L, 1L}, new long[] {4L}, durs, 0)
                            .error().status());
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Compute.tdtTransducerForwardLoss(
                            null, durH, new int[] {1, 2}, new long[] {2L}, new long[] {4L}, durs, 0)
                            .error().status());
        }

        // 5. TDT greedy decode (including dynamic buffer retry with initialCap=1)
        float[] decTok = new float[4 * 4];
        Arrays.fill(decTok, -10.0f);
        float[] decDur = new float[4 * 3];
        Arrays.fill(decDur, -10.0f);
        decTok[0 * 4 + 2] = 10.0f;
        decDur[0 * 3 + 2] = 10.0f;
        decTok[2 * 4 + 0] = 10.0f;
        decDur[2 * 3 + 2] = 10.0f;
        try (Tensor decTokH = Tensor.fromF32Finite(decTok, new long[] {4L, 4L}).unwrap();
             Tensor decDurH = Tensor.fromF32Finite(decDur, new long[] {4L, 3L}).unwrap()) {
            TdtDecodeOutput dec = Compute.tdtGreedyDecode(decTokH, decDurH, durs, 0, 4L).unwrap();
            assertArrayEquals(new int[] {2}, dec.tokens());
            assertArrayEquals(new long[] {0L}, dec.timestamps());
            assertEquals(2L, dec.framesSkipped());
        }

        float[] decTok2 = new float[4 * 4];
        Arrays.fill(decTok2, -10.0f);
        float[] decDur2 = new float[4 * 3];
        Arrays.fill(decDur2, -10.0f);
        decTok2[0 * 4 + 1] = 10.0f;
        decDur2[0 * 3 + 2] = 10.0f;
        decTok2[2 * 4 + 3] = 10.0f;
        decDur2[2 * 3 + 2] = 10.0f;
        try (Tensor decTok2H = Tensor.fromF32Finite(decTok2, new long[] {4L, 4L}).unwrap();
             Tensor decDur2H = Tensor.fromF32Finite(decDur2, new long[] {4L, 3L}).unwrap()) {
            TdtDecodeOutput dec2 =
                    Compute.tdtGreedyDecode(decTok2H, decDur2H, durs, 0, 4L, 1L, true).unwrap();
            assertArrayEquals(new int[] {1, 3}, dec2.tokens());
            assertArrayEquals(new long[] {0L, 2L}, dec2.timestamps());
            assertEquals(2L, dec2.framesSkipped());
        }

        // 6 & 7. FAST DCT action encode / decode round-trip
        float[] actData = pseudoVec(2 * 8 * 4, 77L);
        try (Tensor actH = Tensor.fromF32Finite(actData, new long[] {2L, 8L, 4L}).unwrap();
             FastDctEncodeOutput enc = Compute.fastDctActionEncode(actH, 100.0f, true).unwrap()) {
            assertNotNull(enc.coeffsF32());
            int[] tokI32 = Compute.tensorToI32Array(enc.tokensI32()).unwrap();
            assertEquals(actData.length, tokI32.length);

            try (Tensor recExact = Compute.fastDctActionDecode(enc.coeffsF32(), 1.0f).unwrap();
                 Tensor recQuant = Compute.fastDctActionDecode(enc.tokensI32(), 100.0f).unwrap()) {
                assertArrayEquals(actData, recExact.toF32Array().unwrap(), 1e-5f);
                assertArrayEquals(actData, recQuant.toF32Array().unwrap(), 0.02f);
            }

            try (FastDctEncodeOutput noCoeffs =
                         Compute.fastDctActionEncode(actH, 50.0f, false).unwrap()) {
                assertNull(noCoeffs.coeffsF32());
            }
            assertEquals(
                    SynopStatus.ERR_NON_FINITE,
                    Compute.fastDctActionEncode(actH, Float.NaN, false).error().status());
            assertEquals(
                    SynopStatus.ERR_INVALID_ARG,
                    Compute.fastDctActionEncode(actH, 0.0f, false).error().status());
            assertEquals(
                    SynopStatus.ERR_INVALID_ARG,
                    Compute.fastDctActionDecode(enc.tokensI32(), -1.0f).error().status());
        }
    }

    @Test
    void rtcBlendPrefixInpaintAndLatentCycleShiftFramesLiveBitExact() {
        // 8. RTC prefix-preserving stitching
        int horizon = 6, actionDim = 2;
        float[] prev = new float[horizon * actionDim];
        float[] prop = new float[horizon * actionDim];
        for (int i = 0; i < prev.length; i++) {
            prev[i] = 1.0f + i;
            prop[i] = 100.0f + i;
        }
        float[] blended = Nn.rtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2L, 2L, 2.0f).unwrap();
        assertEquals(prev.length, blended.length);
        for (int i = 0; i < 4; i++) {
            assertEquals(Float.floatToRawIntBits(prev[i]), Float.floatToRawIntBits(blended[i]));
        }
        assertTrue(blended[4] > prev[4] && blended[4] < prop[4]);
        assertTrue(blended[6] > blended[4] && blended[6] < prop[6]);
        for (int i = 8; i < 12; i++) {
            assertEquals(Float.floatToRawIntBits(prop[i]), Float.floatToRawIntBits(blended[i]));
        }

        assertEquals(
                SynopStatus.ERR_NULL_POINTER,
                Nn.rtcBlendPrefixInpaint(null, prop, horizon, actionDim, 2L, 2L, 2.0f).error().status());
        assertEquals(
                SynopStatus.ERR_NON_FINITE,
                Nn.rtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2L, 2L, Float.NaN).error().status());
        assertEquals(
                SynopStatus.ERR_INVALID_ARG,
                Nn.rtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2L, 2L, 0.0f).error().status());
        float[] nanPrev = prev.clone();
        nanPrev[0] = Float.NaN;
        assertEquals(
                SynopStatus.ERR_NON_FINITE,
                Nn.rtcBlendPrefixInpaint(nanPrev, prop, horizon, actionDim, 2L, 2L, 2.0f).error().status());

        // 9. Latent cycle shift/unshift over 4D [B=1, F=4, S=2, D=2]
        float[] data = new float[16];
        for (int i = 0; i < data.length; i++) {
            data[i] = i * 0.5f - 3.25f;
        }
        try (Tensor latent = Tensor.fromF32Finite(data, new long[] {1L, 4L, 2L, 2L}).unwrap();
             Tensor shifted = Nn.latentCycleShiftFrames(latent, 3L, false).unwrap();
             Tensor unshifted = Nn.latentCycleShiftFrames(shifted, 3L, true).unwrap();
             Tensor bad2d = Tensor.fromF32Finite(data, new long[] {4L, 4L}).unwrap()) {
            float[] shVals = shifted.toF32Array().unwrap();
            float[] unVals = unshifted.toF32Array().unwrap();
            for (int i = 0; i < 4; i++) {
                assertEquals(Float.floatToRawIntBits(data[3 * 4 + i]), Float.floatToRawIntBits(shVals[i]));
            }
            for (int i = 0; i < 16; i++) {
                assertEquals(Float.floatToRawIntBits(data[i]), Float.floatToRawIntBits(unVals[i]));
            }
            assertEquals(
                    SynopStatus.ERR_INVALID_ARG,
                    Nn.latentCycleShiftFrames(bad2d, 1L, false).error().status());
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Nn.latentCycleShiftFrames(null, 1L, false).error().status());
        }
    }

    @Test
    void meanFlowAndShortcutScfmFiniteDifferenceLiveCorrectness() {
        // 10. MeanFlow step
        double[] up = {0.6, -0.4, 1.1, 0.2};
        double[] vt = {1.0, -0.1, 0.8, 0.5};
        double[] jvp = {0.2, 0.3, -0.5, 0.1};

        MeanFlowStepOutput mf =
                Rl.meanFlowStep(up, vt, jvp, 0.25, 0.75, 1.0, 1e-2, 0.5, true).unwrap();
        assertEquals(0.5, mf.result().intervalSpan(), 1e-12);
        assertTrue(mf.result().loss() > 0.0 && mf.result().adaptiveWeight() > 0.0);
        assertEquals(4, mf.uTarget().length);
        assertEquals(4, mf.dUPred().length);

        double eps = 1e-6;
        for (int k = 0; k < 4; k++) {
            double[] upP = up.clone();
            double[] upM = up.clone();
            upP[k] += eps;
            upM[k] -= eps;
            double lp = Rl.meanFlowStep(upP, vt, jvp, 0.25, 0.75, 1.0, 1e-2, 0.5, false)
                    .unwrap().result().effectivePotentialLoss();
            double lm = Rl.meanFlowStep(upM, vt, jvp, 0.25, 0.75, 1.0, 1e-2, 0.5, false)
                    .unwrap().result().effectivePotentialLoss();
            assertEquals((lp - lm) / (2.0 * eps), mf.dUPred()[k], 1e-7);
        }
        assertEquals(
                SynopStatus.ERR_INVALID_ARG,
                Rl.meanFlowStep(up, vt, jvp, 0.9, 0.2, 1.0, 1e-3, null, false).error().status());
        assertEquals(
                SynopStatus.ERR_NULL_POINTER,
                Rl.meanFlowStep(null, vt, jvp, 0.25, 0.75, 1.0, 1e-3, null, false).error().status());

        // 11. Shortcut / SCFM step
        double[] s2d = {0.7, -0.3, 0.5};
        double[] s1 = {0.4, -0.2, 0.6};
        double[] s2 = {0.8, -0.6, 0.2};
        double[] sBase = {0.5, -0.1, 0.9};
        double[] vTrue = {0.3, 0.2, 0.4};
        double[] sCum = {0.65, -0.35, 0.45};

        ShortcutScfmStepOutput sc = Rl.shortcutScfmStep(
                s2d, s1, s2, 0.25, 0.25, sBase, vTrue, sCum, 1.0, 0.25, 0.1, true).unwrap();
        for (int i = 0; i < 3; i++) {
            assertEquals(0.5 * (s1[i] + s2[i]), sc.sTarget()[i], 1e-12);
        }
        for (int k = 0; k < 3; k++) {
            double[] p = s2d.clone();
            double[] m = s2d.clone();
            p[k] += eps;
            m[k] -= eps;
            double lp = Rl.shortcutScfmStep(
                    p, s1, s2, 0.25, 0.25, sBase, vTrue, sCum, 1.0, 0.25, 0.1, false)
                    .unwrap().result().totalLoss();
            double lm = Rl.shortcutScfmStep(
                    m, s1, s2, 0.25, 0.25, sBase, vTrue, sCum, 1.0, 0.25, 0.1, false)
                    .unwrap().result().totalLoss();
            assertEquals((lp - lm) / (2.0 * eps), sc.dS2d()[k], 1e-7);
        }

        ShortcutScfmStepOutput scNoFm = Rl.shortcutScfmStep(
                s2d, s1, s2, 0.25, 0.25, null, null, null, 1.0, 0.0, 0.0, true).unwrap();
        assertArrayEquals(new double[] {0.0, 0.0, 0.0}, scNoFm.dSBase(), 0.0);
        assertEquals(
                SynopStatus.ERR_INVALID_ARG,
                Rl.shortcutScfmStep(
                        s2d, s1, s2, 0.25, 0.25, sBase, null, null, 1.0, 0.25, 0.0, false)
                        .error().status());
    }

    @Test
    void grpoGuardNegativeWerReinFlowAndFqlLiveCorrectness() {
        // 12. GRPO-Guard regulated ratio
        double[] noisy = {-2.0, -0.5, 0.5, 2.0};
        GrpoGuardOutput ggDef = Rl.grpoGuardRegulatedRatio(noisy, null, true).unwrap();
        assertTrue(ggDef.result().normalizationScale() > 1.0);
        assertEquals(4, ggDef.normalizedLogRatios().length);
        assertEquals(4, ggDef.unclippedRatios().length);
        assertEquals(4, ggDef.regulatedRatios().length);
        for (double r : ggDef.regulatedRatios()) {
            assertTrue(r >= 0.8 - 1e-12 && r <= 1.28 + 1e-12);
        }

        GrpoGuardConfig customGg = new GrpoGuardConfig(0.15, 1e-8, 0.1, 0.15, true, true);
        GrpoGuardOutput ggCustom = Rl.grpoGuardRegulatedRatio(noisy, customGg, true).unwrap();
        for (double r : ggCustom.regulatedRatios()) {
            assertTrue(r >= 0.9 - 1e-12 && r <= 1.15 + 1e-12);
        }
        assertEquals(
                SynopStatus.ERR_NULL_POINTER,
                Rl.grpoGuardRegulatedRatio(null, null, false).error().status());

        // 13. Negative WER reward
        assertEquals(0.0, Rl.negativeWerReward(List.of("hello", "world"), List.of("hello", "world")).unwrap(), 1e-12);
        assertEquals(-0.5, Rl.negativeWerReward(List.of("hello", "world"), List.of("hello", "rust")).unwrap(), 1e-12);
        assertEquals(0.0, Rl.negativeWerReward(List.of(), List.of()).unwrap(), 1e-12);
        assertEquals(
                SynopStatus.ERR_NULL_POINTER,
                Rl.negativeWerReward(null, List.of()).error().status());
        assertEquals(
                SynopStatus.ERR_NULL_POINTER,
                Rl.negativeWerReward(Arrays.asList("a", null), List.of("a")).error().status());

        // 14. ReinFlow step loss + finite-difference wrt mu & logSigma
        double[] mu = {0.1, -0.2, 0.3, 0.4};
        double[] ls = {-0.5, -0.3, -0.4, -0.2};
        double[] act = {0.2, -0.1, 0.25, 0.55};
        ReinFlowConfig rfCfg = new ReinFlowConfig(
                0.2, 0.2, 0.05, 0.1, -10.0, 2.0, KlEstimator.K3, false);

        ReinFlowStepOutput rf = Rl.reinFlowStepLoss(
                mu, ls, act, 2L, 2L, -2.1, 0.8, -2.3, rfCfg, true).unwrap();
        assertEquals(2, rf.perStepLogProbs().length);
        assertEquals(rf.result().totalLogProb(), rf.perStepLogProbs()[0] + rf.perStepLogProbs()[1], 1e-12);

        double eps = 1e-6;
        for (int idx = 0; idx < 4; idx++) {
            double[] mp = mu.clone();
            double[] mm = mu.clone();
            mp[idx] += eps;
            mm[idx] -= eps;
            double rp = Rl.reinFlowStepLoss(mp, ls, act, 2L, 2L, -2.1, 0.8, -2.3, rfCfg, false)
                    .unwrap().result().totalLoss();
            double rm = Rl.reinFlowStepLoss(mm, ls, act, 2L, 2L, -2.1, 0.8, -2.3, rfCfg, false)
                    .unwrap().result().totalLoss();
            assertEquals((rp - rm) / (2.0 * eps), rf.dMuFlat()[idx], 1e-6);

            double[] lp = ls.clone();
            double[] lm = ls.clone();
            lp[idx] += eps;
            lm[idx] -= eps;
            double rlp = Rl.reinFlowStepLoss(mu, lp, act, 2L, 2L, -2.1, 0.8, -2.3, rfCfg, false)
                    .unwrap().result().totalLoss();
            double rlm = Rl.reinFlowStepLoss(mu, lm, act, 2L, 2L, -2.1, 0.8, -2.3, rfCfg, false)
                    .unwrap().result().totalLoss();
            assertEquals((rlp - rlm) / (2.0 * eps), rf.dLogSigmaFlat()[idx], 1e-6);
        }

        ReinFlowStepOutput rfDef =
                Rl.reinFlowStepLoss(mu, ls, act, 2L, 2L, -2.1, 0.8, null, null, false).unwrap();
        assertTrue(Double.isFinite(rfDef.result().totalLoss()));
        assertEquals(
                SynopStatus.ERR_NULL_POINTER,
                Rl.reinFlowStepLoss(null, ls, act, 2L, 2L, -2.1, 0.8, null, rfCfg, false).error().status());

        // 15. Flow Q-Learning (FQL) step
        double[] vPred = {0.6, -0.2, 0.9};
        double[] a0 = {0.1, 0.2, -0.3};
        double[] a1 = {0.8, -0.1, 0.5};
        double[] a1Step = {0.5, 0.0, 0.4};
        double[] aFlowSg = {0.7, -0.1, 0.45};
        double[] dQDa = {0.3, -0.4, 0.2};
        FqlConfig fqlCfg = new FqlConfig(0.99, 4.0, 1.0, 0.5, 1.2);

        FqlStepOutput fql = Rl.fqlStep(
                vPred, a0, a1, a1Step, aFlowSg, dQDa,
                1.5, 1.0, false, 2.0, 1.8, fqlCfg, true).unwrap();
        assertEquals(1.0 + 0.99 * 2.0, fql.result().tdTarget(), 1e-12);
        for (int i = 0; i < 3; i++) {
            assertTrue(Double.isFinite(fql.dVPred()[i]));
            double expected = 1.2 * (-dQDa[i] + 4.0 * (2.0 / 3.0) * (a1Step[i] - aFlowSg[i]));
            assertEquals(expected, fql.dA1Step()[i], 1e-12);
        }

        FqlStepOutput fqlDone = Rl.fqlStep(
                vPred, a0, a1, a1Step, aFlowSg, dQDa,
                1.5, 1.0, true, 2.0, 1.8, null, false).unwrap();
        assertEquals(1.0, fqlDone.result().tdTarget(), 1e-12);
        assertEquals(
                SynopStatus.ERR_NON_FINITE,
                Rl.fqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa,
                        Double.NaN, 1.0, false, 2.0, 1.8, fqlCfg, false).error().status());
        assertEquals(
                SynopStatus.ERR_NULL_POINTER,
                Rl.fqlStep(null, a0, a1, a1Step, aFlowSg, dQDa,
                        1.5, 1.0, false, 2.0, 1.8, fqlCfg, false).error().status());
    }
}
