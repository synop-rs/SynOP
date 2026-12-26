using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using SynOP.Compute;
using SynOP.Core;
using SynOP.Native;
using SynOP.Nn;
using SynOP.Rl;
using SynOP.Safety;
using Xunit;

namespace SynOP.Tests
{
    public sealed class MultimodalFrontierTests
    {
        private static float[] PseudoVec(int len, ulong seed)
        {
            ulong s = unchecked(seed * 6364136223846793005UL + 1UL);
            float[] outArr = new float[len];
            for (int i = 0; i < len; i++)
            {
                s = unchecked(s * 6364136223846793005UL + 1442695040888963407UL);
                float u = (float)(s >> 33) / (float)(1UL << 31);
                outArr[i] = (u - 0.5f) * 2.0f;
            }
            return outArr;
        }

        [Fact]
        public void EightNewRlPodStructSizesMatchC99StaticAsserts()
        {
            Assert.Equal(64, Unsafe.SizeOf<SynopMeanFlowResult>());
            Assert.Equal(48, Unsafe.SizeOf<SynopShortcutScfmResult>());
            Assert.Equal(40, Unsafe.SizeOf<SynopGrpoGuardConfig>());
            Assert.Equal(32, Unsafe.SizeOf<SynopGrpoGuardResult>());
            Assert.Equal(56, Unsafe.SizeOf<SynopReinFlowConfig>());
            Assert.Equal(64, Unsafe.SizeOf<SynopReinFlowResult>());
            Assert.Equal(40, Unsafe.SizeOf<SynopFqlConfig>());
            Assert.Equal(64, Unsafe.SizeOf<SynopFqlResult>());
        }

        [Fact]
        public void RadialSvg2AndSageAttentionLiveNumericalCorrectness()
        {
            const int b = 1, hq = 4, hkv = 2, frames = 4, sp = 4, d = 8;
            const int n = frames * sp;
            float[] qv = PseudoVec(b * hq * n * d, 11UL);
            float[] kv = PseudoVec(b * hkv * n * d, 22UL);
            float[] vv = PseudoVec(b * hkv * n * d, 33UL);

            using Tensor q = Tensor.FromF32Finite(qv, new long[] { b, hq, n, d }).Unwrap();
            using Tensor k = Tensor.FromF32Finite(kv, new long[] { b, hkv, n, d }).Unwrap();
            using Tensor v = Tensor.FromF32Finite(vv, new long[] { b, hkv, n, d }).Unwrap();

            using SdpaOutput sdpa = SynopCompute.Sdpa(q, k, v, isCausal: false).Unwrap();
            float[] sdpaVals = sdpa.Output.ToF32Array().Unwrap();

            // 1. Radial spatiotemporal attention: dense single-frame match & multi-frame causal sparse
            using (SparseAttnOutput radDense = SynopCompute.RadialSpatiotemporalAttn(q, k, v, 1, (nuint)n, (nuint)n, causalTemporal: false).Unwrap())
            {
                Assert.InRange(Math.Abs(radDense.Density - 1.0f), 0.0f, 1e-6f);
                float[] radVals = radDense.Output.ToF32Array().Unwrap();
                Assert.Equal(sdpaVals.Length, radVals.Length);
                for (int i = 0; i < sdpaVals.Length; i++)
                {
                    Assert.InRange(Math.Abs(radVals[i] - sdpaVals[i]), 0.0f, 1e-5f);
                }
            }

            using (SparseAttnOutput radSparse = SynopCompute.RadialSpatiotemporalAttn(q, k, v, frames, sp, 2, causalTemporal: true).Unwrap())
            {
                Assert.True(radSparse.Density > 0.0f && radSparse.Density < 1.0f);
                float[] sparseVals = radSparse.Output.ToF32Array().Unwrap();
                Assert.All(sparseVals, val => Assert.True(float.IsFinite(val)));
            }

            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopCompute.RadialSpatiotemporalAttn(null!, k, v, 1, (nuint)n, (nuint)n).Error.Code);

            // 2. SVG2 semantic block-sparse attention: dense match when topK == numClusters + sparse path
            using (SparseAttnOutput svgDense = SynopCompute.Svg2SemanticBlockSparseAttn(q, k, v, 4, 4, 3, causal: false).Unwrap())
            {
                Assert.InRange(Math.Abs(svgDense.Density - 1.0f), 0.0f, 1e-6f);
                float[] svgVals = svgDense.Output.ToF32Array().Unwrap();
                for (int i = 0; i < sdpaVals.Length; i++)
                {
                    Assert.InRange(Math.Abs(svgVals[i] - sdpaVals[i]), 0.0f, 1e-5f);
                }
            }

            using (SparseAttnOutput svgSparse = SynopCompute.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 3, causal: false).Unwrap())
            {
                Assert.True(svgSparse.Density > 0.0f && svgSparse.Density < 1.0f);
                Assert.All(svgSparse.Output.ToF32Array().Unwrap(), val => Assert.True(float.IsFinite(val)));
            }

            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopCompute.Svg2SemanticBlockSparseAttn(q, null!, v, 4, 2).Error.Code);

            // 3. SageAttention: outlier-smoothed INT8 quantized attention close to dense SDPA
            using (Tensor sageOut = SynopCompute.SageSmoothQuantAttn(q, k, v, blockSize: 4, causal: false).Unwrap())
            {
                float[] sageVals = sageOut.ToF32Array().Unwrap();
                float maxErr = 0.0f;
                for (int i = 0; i < sdpaVals.Length; i++)
                {
                    float err = Math.Abs(sageVals[i] - sdpaVals[i]);
                    if (err > maxErr) maxErr = err;
                }
                Assert.True(maxErr < 0.05f, $"SageAttention maxErr={maxErr} exceeded 0.05");
            }

            using (Tensor sageCausal = SynopCompute.SageSmoothQuantAttn(q, k, v, blockSize: 4, causal: true).Unwrap())
            {
                Assert.All(sageCausal.ToF32Array().Unwrap(), val => Assert.True(float.IsFinite(val)));
            }

            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopCompute.SageSmoothQuantAttn(q, k, null!, blockSize: 4).Error.Code);
        }

        [Fact]
        public void TdtLossDecodeAndFastDctActionCodecLiveCorrectness()
        {
            // 4. TDT transducer forward loss: B=1, T=4, U+1=3, V=4, D_dur=3 ([0, 1, 2])
            float[] tokData = new float[4 * 3 * 4];
            Array.Fill(tokData, 0.1f);
            float[] durData = new float[4 * 3 * 3];
            Array.Fill(durData, 0.2f);
            using Tensor tokH = Tensor.FromF32Finite(tokData, new long[] { 1, 4, 3, 4 }).Unwrap();
            using Tensor durH = Tensor.FromF32Finite(durData, new long[] { 1, 4, 3, 3 }).Unwrap();

            uint[] targetsFlat = new uint[] { 1u, 2u };
            nuint[] targetLens = new nuint[] { 2 };
            nuint[] inputLens = new nuint[] { 4 };
            nuint[] durs = new nuint[] { 0, 1, 2 };

            float loss = SynopCompute.TdtTransducerForwardLoss(
                tokH, durH, targetsFlat, targetLens, inputLens, durs, blankId: 0u).Unwrap();
            Assert.True(float.IsFinite(loss) && loss > 0.0f);

            // Batch length mismatch rejected
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SynopCompute.TdtTransducerForwardLoss(
                    tokH, durH, targetsFlat, new nuint[] { 1, 1 }, inputLens, durs, 0u).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopCompute.TdtTransducerForwardLoss(
                    null!, durH, targetsFlat, targetLens, inputLens, durs, 0u).Error.Code);

            // 5. TDT greedy decode: frame 0 emits token 2 with dur=2 (skips frame 1),
            //    frame 2 emits blank (0) with dur=2 (skips frame 3) -> 1 token, 2 skipped frames.
            float[] decTok = new float[4 * 4];
            Array.Fill(decTok, -10.0f);
            float[] decDur = new float[4 * 3];
            Array.Fill(decDur, -10.0f);
            decTok[0 * 4 + 2] = 10.0f;
            decDur[0 * 3 + 2] = 10.0f;
            decTok[2 * 4 + 0] = 10.0f;
            decDur[2 * 3 + 2] = 10.0f;
            using Tensor decTokH = Tensor.FromF32Finite(decTok, new long[] { 4, 4 }).Unwrap();
            using Tensor decDurH = Tensor.FromF32Finite(decDur, new long[] { 4, 3 }).Unwrap();

            TdtDecodeOutput decoded = SynopCompute.TdtGreedyDecode(
                decTokH, decDurH, durs, blankId: 0u, maxSymbolsPerStep: 4).Unwrap();
            Assert.Single(decoded.Tokens);
            Assert.Equal(2u, decoded.Tokens[0]);
            Assert.Single(decoded.Timestamps);
            Assert.Equal((nuint)0, decoded.Timestamps[0]);
            Assert.Equal((nuint)2, decoded.FramesSkipped);

            // Dynamic buffer retry with initialCap=1 when 2 tokens are emitted
            float[] decTok2 = new float[4 * 4];
            Array.Fill(decTok2, -10.0f);
            float[] decDur2 = new float[4 * 3];
            Array.Fill(decDur2, -10.0f);
            decTok2[0 * 4 + 1] = 10.0f;
            decDur2[0 * 3 + 2] = 10.0f;
            decTok2[2 * 4 + 3] = 10.0f;
            decDur2[2 * 3 + 2] = 10.0f;
            using Tensor decTok2H = Tensor.FromF32Finite(decTok2, new long[] { 4, 4 }).Unwrap();
            using Tensor decDur2H = Tensor.FromF32Finite(decDur2, new long[] { 4, 3 }).Unwrap();
            TdtDecodeOutput decoded2 = SynopCompute.TdtGreedyDecode(
                decTok2H, decDur2H, durs, blankId: 0u, maxSymbolsPerStep: 4, initialCap: 1, includeTimestamps: true).Unwrap();
            Assert.Equal(new uint[] { 1u, 3u }, decoded2.Tokens);
            Assert.Equal(new nuint[] { 0, 2 }, decoded2.Timestamps);
            Assert.Equal((nuint)2, decoded2.FramesSkipped);

            // 6 & 7. FAST DCT action encode/decode round-trip
            float[] actData = PseudoVec(2 * 8 * 4, 77UL);
            using Tensor actH = Tensor.FromF32Finite(actData, new long[] { 2, 8, 4 }).Unwrap();
            using FastDctEncodeOutput encoded = SynopCompute.FastDctActionEncode(actH, scale: 100.0f, returnCoeffs: true).Unwrap();
            Assert.NotNull(encoded.CoeffsF32);
            int[] tokI32 = SynopCompute.TensorToI32Array(encoded.TokensI32).Unwrap();
            Assert.Equal(actData.Length, tokI32.Length);

            using Tensor recExact = SynopCompute.FastDctActionDecode(encoded.CoeffsF32!, scale: 1.0f).Unwrap();
            using Tensor recQuant = SynopCompute.FastDctActionDecode(encoded.TokensI32, scale: 100.0f).Unwrap();
            float[] exactVals = recExact.ToF32Array().Unwrap();
            float[] quantVals = recQuant.ToF32Array().Unwrap();
            for (int i = 0; i < actData.Length; i++)
            {
                Assert.InRange(Math.Abs(exactVals[i] - actData[i]), 0.0f, 1e-5f);
                Assert.InRange(Math.Abs(quantVals[i] - actData[i]), 0.0f, 0.02f);
            }

            // Optional coeffs omitted + invalid scale checks
            using (FastDctEncodeOutput noCoeffs = SynopCompute.FastDctActionEncode(actH, scale: 50.0f, returnCoeffs: false).Unwrap())
            {
                Assert.Null(noCoeffs.CoeffsF32);
            }
            Assert.Equal(SynopStatus.ErrNonFinite, SynopCompute.FastDctActionEncode(actH, float.NaN).Error.Code);
            Assert.Equal(SynopStatus.ErrInvalidArg, SynopCompute.FastDctActionEncode(actH, 0.0f).Error.Code);
            Assert.Equal(SynopStatus.ErrInvalidArg, SynopCompute.FastDctActionDecode(encoded.TokensI32, -1.0f).Error.Code);
        }

        [Fact]
        public void RtcBlendPrefixInpaintAndLatentCycleShiftFramesLiveBitExact()
        {
            // 8. RTC prefix-preserving chunk stitching
            const int horizon = 6, actionDim = 2;
            float[] prev = new float[horizon * actionDim];
            float[] prop = new float[horizon * actionDim];
            for (int i = 0; i < prev.Length; i++)
            {
                prev[i] = 1.0f + i;
                prop[i] = 100.0f + i;
            }

            float[] blended = NnUtils.RtcBlendPrefixInpaint(
                prev, prop, horizon, actionDim, committedPrefixLen: 2, delaySteps: 2, softMaskDecay: 2.0f).Unwrap();
            Assert.Equal(prev.Length, blended.Length);

            // Prefix steps [0, 1] are bit-identical to prev
            for (int i = 0; i < 4; i++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(prev[i]), BitConverter.SingleToInt32Bits(blended[i]));
            }
            // Transition steps [2, 3] strictly interpolate toward proposed
            Assert.True(blended[4] > prev[4] && blended[4] < prop[4]);
            Assert.True(blended[6] > blended[4] && blended[6] < prop[6]);
            // Suffix steps [4, 5] are bit-identical to proposed
            for (int i = 8; i < 12; i++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(prop[i]), BitConverter.SingleToInt32Bits(blended[i]));
            }

            // Validation guards
            Assert.Equal(
                SynopStatus.ErrNonFinite,
                NnUtils.RtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2, 2, float.NaN).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                NnUtils.RtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2, 2, 0.0f).Error.Code);
            float[] nanPrev = (float[])prev.Clone();
            nanPrev[0] = float.NaN;
            Assert.Equal(
                SynopStatus.ErrNonFinite,
                NnUtils.RtcBlendPrefixInpaint(nanPrev, prop, horizon, actionDim, 2, 2, 2.0f).Error.Code);

            // 9. Latent cycle shift/unshift over 4D [B=1, F=4, S=2, D=2]
            float[] data = new float[16];
            for (int i = 0; i < data.Length; i++) data[i] = i * 0.5f - 3.25f;
            using Tensor latent = Tensor.FromF32Finite(data, new long[] { 1, 4, 2, 2 }).Unwrap();
            using Tensor shifted = NnUtils.LatentCycleShiftFrames(latent, 3, inverse: false).Unwrap();
            using Tensor unshifted = NnUtils.LatentCycleShiftFrames(shifted, 3, inverse: true).Unwrap();

            float[] shVals = shifted.ToF32Array().Unwrap();
            float[] unVals = unshifted.ToF32Array().Unwrap();
            for (int i = 0; i < 4; i++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(data[3 * 4 + i]), BitConverter.SingleToInt32Bits(shVals[i]));
            }
            for (int i = 0; i < 16; i++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(data[i]), BitConverter.SingleToInt32Bits(unVals[i]));
            }

            // Non-4D rejected & null rejected
            using Tensor bad2d = Tensor.FromF32Finite(data, new long[] { 4, 4 }).Unwrap();
            Assert.Equal(SynopStatus.ErrInvalidArg, NnUtils.LatentCycleShiftFrames(bad2d, 1).Error.Code);
            Assert.Equal(SynopStatus.ErrNullPointer, NnUtils.LatentCycleShiftFrames(null!, 1).Error.Code);
        }

        [Fact]
        public void MeanFlowAndShortcutScfmFiniteDifferenceLiveCorrectness()
        {
            // 10. MeanFlow step
            double[] up = new double[] { 0.6, -0.4, 1.1, 0.2 };
            double[] vt = new double[] { 1.0, -0.1, 0.8, 0.5 };
            double[] jvp = new double[] { 0.2, 0.3, -0.5, 0.1 };

            MeanFlowStepOutput mf = RlOps.MeanFlowStep(
                up, vt, jvp, r: 0.25, t: 0.75, adaptiveP: 1.0, adaptiveC: 1e-2, jvpClipNorm: 0.5).Unwrap();
            Assert.InRange(Math.Abs(mf.Result.IntervalSpan - 0.5), 0.0, 1e-12);
            Assert.True(mf.Result.Loss > 0.0 && mf.Result.AdaptiveWeight > 0.0);
            Assert.Equal(4, mf.UTarget.Length);
            Assert.Equal(4, mf.DUPred.Length);

            const double eps = 1e-6;
            for (int k = 0; k < 4; k++)
            {
                double[] upP = (double[])up.Clone();
                double[] upM = (double[])up.Clone();
                upP[k] += eps;
                upM[k] -= eps;
                double lp = RlOps.MeanFlowStep(upP, vt, jvp, 0.25, 0.75, 1.0, 1e-2, 0.5, computeVectors: false)
                    .Unwrap().Result.EffectivePotentialLoss;
                double lm = RlOps.MeanFlowStep(upM, vt, jvp, 0.25, 0.75, 1.0, 1e-2, 0.5, computeVectors: false)
                    .Unwrap().Result.EffectivePotentialLoss;
                double fd = (lp - lm) / (2.0 * eps);
                Assert.InRange(Math.Abs(mf.DUPred[k] - fd), 0.0, 1e-7);
            }
            Assert.Equal(SynopStatus.ErrInvalidArg, RlOps.MeanFlowStep(up, vt, jvp, r: 0.9, t: 0.2).Error.Code);

            // 11. Shortcut / SCFM step
            double[] s2d = new double[] { 0.7, -0.3, 0.5 };
            double[] s1 = new double[] { 0.4, -0.2, 0.6 };
            double[] s2 = new double[] { 0.8, -0.6, 0.2 };
            double[] sBase = new double[] { 0.5, -0.1, 0.9 };
            double[] vTrue = new double[] { 0.3, 0.2, 0.4 };
            double[] sCum = new double[] { 0.65, -0.35, 0.45 };

            ShortcutScfmStepOutput sc = RlOps.ShortcutScfmStep(
                s2d, s1, s2, t: 0.25, stepSizeD: 0.25,
                fmSBase: sBase, fmVTrue: vTrue, cumulativeTarget: sCum,
                scWeight: 1.0, fmWeight: 0.25, cumulativeWeight: 0.1).Unwrap();
            for (int i = 0; i < 3; i++)
            {
                Assert.InRange(Math.Abs(sc.STarget[i] - 0.5 * (s1[i] + s2[i])), 0.0, 1e-12);
            }
            for (int k = 0; k < 3; k++)
            {
                double[] p = (double[])s2d.Clone();
                double[] m = (double[])s2d.Clone();
                p[k] += eps;
                m[k] -= eps;
                double lp = RlOps.ShortcutScfmStep(
                    p, s1, s2, 0.25, 0.25, sBase, vTrue, sCum, 1.0, 0.25, 0.1, computeVectors: false)
                    .Unwrap().Result.TotalLoss;
                double lm = RlOps.ShortcutScfmStep(
                    m, s1, s2, 0.25, 0.25, sBase, vTrue, sCum, 1.0, 0.25, 0.1, computeVectors: false)
                    .Unwrap().Result.TotalLoss;
                double fd = (lp - lm) / (2.0 * eps);
                Assert.InRange(Math.Abs(sc.DS2d[k] - fd), 0.0, 1e-7);
            }

            // No FM anchor -> dSBase zero-filled; half-supplied FM anchor -> ErrInvalidArg
            ShortcutScfmStepOutput scNoFm = RlOps.ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25).Unwrap();
            Assert.All(scNoFm.DSBase, x => Assert.Equal(0.0, x));
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                RlOps.ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, fmSBase: sBase).Error.Code);
        }

        [Fact]
        public void GrpoGuardNegativeWerReinFlowAndFqlLiveCorrectness()
        {
            // 12. GRPO-Guard regulated ratio
            double[] noisy = new double[] { -2.0, -0.5, 0.5, 2.0 };
            GrpoGuardOutput ggDefault = RlOps.GrpoGuardRegulatedRatio(noisy).Unwrap();
            Assert.True(ggDefault.Result.NormalizationScale > 1.0);
            Assert.Equal(4, ggDefault.NormalizedLogRatios.Length);
            Assert.Equal(4, ggDefault.UnclippedRatios.Length);
            Assert.Equal(4, ggDefault.RegulatedRatios.Length);
            foreach (double r in ggDefault.RegulatedRatios)
            {
                Assert.InRange(r, 0.8 - 1e-12, 1.28 + 1e-12);
            }

            GrpoGuardConfig customGg = new GrpoGuardConfig(
                targetStd: 0.15, varianceEps: 1e-8, epsLow: 0.1, epsHigh: 0.15,
                centerLogRatios: true, alwaysNormalize: true);
            GrpoGuardOutput ggCustom = RlOps.GrpoGuardRegulatedRatio(noisy, customGg).Unwrap();
            foreach (double r in ggCustom.RegulatedRatios)
            {
                Assert.InRange(r, 0.9 - 1e-12, 1.15 + 1e-12);
            }

            // 13. Negative WER reward
            Assert.InRange(
                Math.Abs(RlOps.NegativeWerReward(new[] { "hello", "world" }, new[] { "hello", "world" }).Unwrap()),
                0.0, 1e-12);
            Assert.InRange(
                Math.Abs(RlOps.NegativeWerReward(new[] { "hello", "world" }, new[] { "hello", "rust" }).Unwrap() - (-0.5)),
                0.0, 1e-12);
            Assert.InRange(
                Math.Abs(RlOps.NegativeWerReward(Array.Empty<string>(), Array.Empty<string>()).Unwrap()),
                0.0, 1e-12);
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                RlOps.NegativeWerReward(null!, Array.Empty<string>()).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                RlOps.NegativeWerReward(new string[] { "a", null! }, new[] { "a" }).Error.Code);

            // 14. ReinFlow step loss + finite-difference wrt mu & logSigma
            double[] mu = new double[] { 0.1, -0.2, 0.3, 0.4 };
            double[] ls = new double[] { -0.5, -0.3, -0.4, -0.2 };
            double[] act = new double[] { 0.2, -0.1, 0.25, 0.55 };
            ReinFlowConfig rfCfg = new ReinFlowConfig(
                clipLow: 0.2, clipHigh: 0.2, entropyCoef: 0.05, klBeta: 0.1,
                minLogSigma: -10.0, maxLogSigma: 2.0, klKind: KlKind.K3, useDrGrpo: false);

            ReinFlowStepOutput rf = RlOps.ReinFlowStepLoss(
                mu, ls, act, numSteps: 2, actionDim: 2,
                oldLogProb: -2.1, advantage: 0.8, refLogProb: -2.3, config: rfCfg).Unwrap();
            Assert.Equal(2, rf.PerStepLogProbs.Length);
            Assert.InRange(
                Math.Abs(rf.PerStepLogProbs[0] + rf.PerStepLogProbs[1] - rf.Result.TotalLogProb),
                0.0, 1e-12);

            const double eps = 1e-6;
            for (int idx = 0; idx < 4; idx++)
            {
                double[] mp = (double[])mu.Clone();
                double[] mm = (double[])mu.Clone();
                mp[idx] += eps;
                mm[idx] -= eps;
                double rp = RlOps.ReinFlowStepLoss(mp, ls, act, 2, 2, -2.1, 0.8, -2.3, rfCfg, computeGradients: false)
                    .Unwrap().Result.TotalLoss;
                double rm = RlOps.ReinFlowStepLoss(mm, ls, act, 2, 2, -2.1, 0.8, -2.3, rfCfg, computeGradients: false)
                    .Unwrap().Result.TotalLoss;
                Assert.InRange(Math.Abs(rf.DMuFlat[idx] - (rp - rm) / (2.0 * eps)), 0.0, 1e-6);

                double[] lp = (double[])ls.Clone();
                double[] lm = (double[])ls.Clone();
                lp[idx] += eps;
                lm[idx] -= eps;
                double rlp = RlOps.ReinFlowStepLoss(mu, lp, act, 2, 2, -2.1, 0.8, -2.3, rfCfg, computeGradients: false)
                    .Unwrap().Result.TotalLoss;
                double rlm = RlOps.ReinFlowStepLoss(mu, lm, act, 2, 2, -2.1, 0.8, -2.3, rfCfg, computeGradients: false)
                    .Unwrap().Result.TotalLoss;
                Assert.InRange(Math.Abs(rf.DLogSigmaFlat[idx] - (rlp - rlm) / (2.0 * eps)), 0.0, 1e-6);
            }

            // Default config (null) also works cleanly
            ReinFlowStepOutput rfDef = RlOps.ReinFlowStepLoss(mu, ls, act, 2, 2, -2.1, 0.8).Unwrap();
            Assert.True(double.IsFinite(rfDef.Result.TotalLoss));

            // 15. Flow Q-Learning (FQL) step
            double[] vPred = new double[] { 0.6, -0.2, 0.9 };
            double[] a0 = new double[] { 0.1, 0.2, -0.3 };
            double[] a1 = new double[] { 0.8, -0.1, 0.5 };
            double[] a1Step = new double[] { 0.5, 0.0, 0.4 };
            double[] aFlowSg = new double[] { 0.7, -0.1, 0.45 };
            double[] dQDa = new double[] { 0.3, -0.4, 0.2 };
            FqlConfig fqlCfg = new FqlConfig(
                gamma: 0.99, alphaDistill: 4.0, bcWeight: 1.0, criticWeight: 0.5, actorWeight: 1.2);

            FqlStepOutput fql = RlOps.FqlStep(
                vPred, a0, a1, a1Step, aFlowSg, dQDa,
                qPred: 1.5, reward: 1.0, done: false, nextTargetQ: 2.0, q1Step: 1.8, config: fqlCfg).Unwrap();
            Assert.InRange(Math.Abs(fql.Result.TdTarget - (1.0 + 0.99 * 2.0)), 0.0, 1e-12);
            Assert.All(fql.DVPred, x => Assert.True(double.IsFinite(x)));
            for (int i = 0; i < 3; i++)
            {
                double expected = 1.2 * (-dQDa[i] + 4.0 * (2.0 / 3.0) * (a1Step[i] - aFlowSg[i]));
                Assert.InRange(Math.Abs(fql.DA1Step[i] - expected), 0.0, 1e-12);
            }

            // Terminal done=true zeroes nextTargetQ bootstrap; NaN rejected
            FqlStepOutput fqlDone = RlOps.FqlStep(
                vPred, a0, a1, a1Step, aFlowSg, dQDa,
                qPred: 1.5, reward: 1.0, done: true, nextTargetQ: 2.0, q1Step: 1.8).Unwrap();
            Assert.InRange(Math.Abs(fqlDone.Result.TdTarget - 1.0), 0.0, 1e-12);
            Assert.Equal(
                SynopStatus.ErrNonFinite,
                RlOps.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, double.NaN, 1.0, false, 2.0, 1.8, fqlCfg).Error.Code);
        }
    }
}
