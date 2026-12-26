using System;
using System.Runtime.CompilerServices;
using SynOP.Audio;
using SynOP.Autograd;
using SynOP.Core;
using SynOP.Inspect;
using SynOP.Native;
using SynOP.Nn;
using SynOP.ThreeD;
using SynOP.Vision;
using Xunit;

namespace SynOP.Tests
{
    public sealed class Stage3Layer3Tests
    {
        [Fact]
        public void All53Stage3PodSizesMatchC99StaticAsserts()
        {
            // Autograd (17 PODs)
            Assert.Equal(16, Unsafe.SizeOf<SynopTapeLossNodeNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopAdamWConfigNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopAdamConfigNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopSgdConfigNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopRmspropConfigNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopAdagradConfigNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopAdadeltaConfigNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopNAdamConfigNative>());
            Assert.Equal(20, Unsafe.SizeOf<SynopRAdamConfigNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopLionConfigNative>());
            Assert.Equal(20, Unsafe.SizeOf<SynopAdafactorConfigNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopMuonConfigNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopLbfgsConfigNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopLbfgsStepResultNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopFixedPointInfoNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopImplicitVjpInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopAutogradRuntimeCatalogNative>());

            // Inspect (22 PODs)
            Assert.Equal(16, Unsafe.SizeOf<SynopNonFiniteCountsNative>());
            Assert.Equal(88, Unsafe.SizeOf<SynopParamSpectralInfoNative>());
            Assert.Equal(88, Unsafe.SizeOf<SynopParamDistributionInfoNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopParamDeltaInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopHessianSpectrumInfoNative>());
            Assert.Equal(64, Unsafe.SizeOf<SynopActivationStatsInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopChannelEqualizationInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopGradConflictInfoNative>());
            Assert.Equal(40, Unsafe.SizeOf<SynopGradSnrInfoNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopLayerQuantMetricsInfoNative>());
            Assert.Equal(80, Unsafe.SizeOf<SynopQuantPathRecInfoNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopQuantRecommendationHeaderNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopAttentionForensicsInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopMoeRoutingForensicsInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopSpikeForensicsInfoNative>());
            Assert.Equal(40, Unsafe.SizeOf<SynopHwTelemetrySampleInfoNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopProbeWeaveDirectiveInfoNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopGradTapInfoNative>());
            Assert.Equal(88, Unsafe.SizeOf<SynopProbeStreamRecordInfoNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopStepBoundaryMarkerInfoNative>());
            Assert.Equal(192, Unsafe.SizeOf<SynopPluginSummaryInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopInspectRuntimeCatalogNative>());

            // NN (7 PODs)
            Assert.Equal(32, Unsafe.SizeOf<SynopNnLlamaConfigNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopNnRaonProjectionMetricsNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopNnMoeTelemetryNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopNnMaskedDiffusionElboNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopNnBitPackedStatsNative>());
            Assert.Equal(32, Unsafe.SizeOf<SynopNnDiffusionStepConfigNative>());
            Assert.Equal(64, Unsafe.SizeOf<SynopNnCatalogNative>());

            // Vision (2), Audio (2), ThreeD (3)
            Assert.Equal(16, Unsafe.SizeOf<SynopVisionBox4Native>());
            Assert.Equal(128, Unsafe.SizeOf<SynopVisionLayerCatalogNative>());
            Assert.Equal(20, Unsafe.SizeOf<SynopAudioStftConfigNative>());
            Assert.Equal(72, Unsafe.SizeOf<SynopAudioCatalogNative>());
            Assert.Equal(72, Unsafe.SizeOf<SynopCameraIntrinsicsNative>());
            Assert.Equal(20, Unsafe.SizeOf<SynopHashGridConfigNative>());
            Assert.Equal(44, Unsafe.SizeOf<SynopThreeDCatalogNative>());
        }

        [Fact]
        public void Layer3AutogradReverseTapeOptimizersAndIl2CppAotJvp()
        {
            Assert.Equal(55u, AutogradOps.RuntimeCatalog().Unwrap().ExportedSymbolCount);

            ReadOnlySpan<long> s2x2 = stackalloc long[] { 2, 2 };
            using Tensor tx = Tensor.FromF32Finite(new float[] { 1f, 2f, 3f, 4f }, s2x2).Unwrap();
            using Tensor tw = Tensor.FromF32Finite(new float[] { 0.5f, -0.5f, 0.25f, 0.75f }, s2x2).Unwrap();
            using Tensor ty = Tensor.FromF32Finite(new float[] { 1f, 1f, 2f, 2f }, s2x2).Unwrap();

            using Tape tape = Tape.Create().Unwrap();
            using TrackedTensor lx = tape.Leaf(tx, false).Unwrap();
            using TrackedTensor lw = tape.Leaf(tw, true).Unwrap();
            using TrackedTensor pred = tape.MatMul(lx, lw, false).Unwrap();
            TapeLossNode loss = tape.MseLoss(pred, ty).Unwrap();
            Assert.True(double.IsFinite(loss.Loss));

            using GradStore grads = tape.BackwardFromLoss(loss.NodeId).Unwrap();
            using Tensor? gw = grads.Get(lw).Unwrap();
            Assert.NotNull(gw);
            gw!.AssertFinite().Unwrap();

            using Optimizer opt = Optimizer.AdamW(new[] { tw }).Unwrap();
            float norm = opt.StepVerified(new[] { tw }, new[] { gw }, 10.0f).Unwrap();
            Assert.True(float.IsFinite(norm));

            // OptimizerStateDict insert + get
            using OptimizerStateDict sd = OptimizerStateDict.Create("adamw", 1).Unwrap();
            sd.InsertTensor("p0.m", s2x2, new float[] { 0.1f, 0.2f, 0.3f, 0.4f }).Unwrap();
            StateTensorEntry got = sd.GetTensor("p0.m").Unwrap();
            Assert.Equal(4, got.Values.Length);
            Assert.Equal(0.4f, got.Values[3], 4);

            // Scheduler
            float lr = AutogradOps.CosineWarmupLr(1e-3f, 1e-5f, 10, 100, 5).Unwrap();
            Assert.InRange(Math.Abs(lr - 6e-4f), 0f, 1e-5f);

            // Forward-mode Dual + IL2CPP AOT static-trampoline JVP: f(x) = x * x => df/dx * v = 2 * x * v
            ReadOnlySpan<long> s2 = stackalloc long[] { 2 };
            using Tensor p = Tensor.FromF32Finite(new float[] { 2f, 3f }, s2).Unwrap();
            using Tensor v = Tensor.FromF32Finite(new float[] { 1f, -1f }, s2).Unwrap();
            using JvpOutput jvp = AutogradOps.Jvp(d => d.Mul(d), p, v).Unwrap();
            float[] jp = jvp.Primal.ToF32Array().Unwrap();
            float[] jt = jvp.Tangent.ToF32Array().Unwrap();
            Assert.Equal(4f, jp[0], 3);
            Assert.Equal(9f, jp[1], 3);
            Assert.Equal(4f, jt[0], 3);
            Assert.Equal(-6f, jt[1], 3);

            using ForwardDualGuard guard = ForwardDualGuard.Enter().Unwrap();
            Assert.Equal(3u, ForwardDualGuard.VerifyNestedEnter(3).Unwrap());
        }

        [Fact]
        public void Layer3NnModulesLlamaAndCatalog()
        {
            Assert.Equal(188u, NnUtils.Catalog().Unwrap().PubUseSymbolCount);

            ReadOnlySpan<long> xShape = stackalloc long[] { 2, 4 };
            using Tensor x = Tensor.FromF32Finite(new float[] { 1f, 0.5f, -0.5f, 2f, -1f, 0.25f, 0.75f, 1.5f }, xShape).Unwrap();
            using Linear lin = Linear.Create(4, 3, true, 42UL).Unwrap();
            using RmsNorm norm = RmsNorm.Create(3, 1e-5f).Unwrap();
            using Tensor y = lin.Forward(x).Unwrap();
            using Tensor yn = norm.Forward(y).Unwrap();
            yn.AssertFinite().Unwrap();

            using Sequential seq = Sequential.Create().Unwrap();
            using UnaryModule u1 = UnaryModule.Linear(4, 4, true, 7UL).Unwrap();
            using UnaryModule u2 = UnaryModule.Activation(ActivationKind.Silu).Unwrap();
            seq.Push(u1).Unwrap();
            seq.Push(u2).Unwrap();
            using Tensor so = seq.Forward(x).Unwrap();
            Assert.Equal((nuint)8, so.Numel().Unwrap());

            using RaonHelmertProjector raon = RaonHelmertProjector.Create(4, 0f).Unwrap();
            using NoiseFlowScheduler rf = NoiseFlowScheduler.RectifiedFlow(1f).Unwrap();
            using LifNeuron lif = LifNeuron.Create(0.9f, 1f, 2f).Unwrap();

            LlamaConfig lcfg = new LlamaConfig(32u, 16u, 1u, 2u, 2u, 32u, 10000f, 1e-5f);
            using LlamaForCausalLM llama = LlamaForCausalLM.Create(lcfg, 42UL).Unwrap();
            using Tensor logits = llama.Forward(new uint[] { 1u, 5u, 9u }, 1, 3).Unwrap();
            Assert.Equal((nuint)(3 * 32), logits.Numel().Unwrap());
        }

        [Fact]
        public void Layer3DLoopStageConfidenceAllMetricsWorkLive()
        {
            float[] probs = new float[] { 0.9f, 0.8f, 0.5f };
            float expectedSum = (float)(Math.Log(0.9) + Math.Log(0.8) + Math.Log(0.5));
            float expectedMean = expectedSum / 3.0f;
            float expectedProd = (float)(0.9 * 0.8 * 0.5);

            float sumScore = NnUtils.DLoopStageConfidence(probs, DLoopConfidenceMetric.SumLogProb).Unwrap();
            float meanScore = NnUtils.DLoopStageConfidence(probs, DLoopConfidenceMetric.MeanLogProb).Unwrap();
            float prodScore = NnUtils.DLoopStageConfidence(probs, DLoopConfidenceMetric.ProductProb).Unwrap();

            Assert.InRange(MathF.Abs(sumScore - expectedSum), 0f, 1e-6f);
            Assert.InRange(MathF.Abs(meanScore - expectedMean), 0f, 1e-6f);
            Assert.InRange(MathF.Abs(prodScore - expectedProd), 0f, 1e-6f);

            // Validation guards
            Assert.True(NnUtils.DLoopStageConfidence(ReadOnlySpan<float>.Empty, DLoopConfidenceMetric.SumLogProb).IsErr);
            Assert.True(NnUtils.DLoopStageConfidence(new float[] { 0.9f, float.NaN }, DLoopConfidenceMetric.SumLogProb).IsErr);
            Assert.True(NnUtils.DLoopStageConfidence(new float[] { 0.9f, -0.1f }, DLoopConfidenceMetric.ProductProb).IsErr);
        }

        [Fact]
        public void Layer3VisionAudioThreeDAndInspect()
        {
            // Vision
            Assert.Equal(43u, SynopVision.LayerCatalog().Unwrap().PubUseSymbolCount);
            VisionBox4[] boxes = new[]
            {
                new VisionBox4(0f, 0f, 10f, 10f),
                new VisionBox4(1f, 1f, 10f, 10f),
                new VisionBox4(50f, 50f, 60f, 60f),
            };
            uint[] kept = SynopVision.Nms2d(boxes, new float[] { 0.95f, 0.80f, 0.70f }, 0.5f).Unwrap();
            Assert.Equal(new uint[] { 0u, 2u }, kept);

            using VisionPipeline pipe = VisionPipeline.Create().Unwrap();
            pipe.AddHorizontalFlip().Unwrap();
            ReadOnlySpan<long> imgShape = stackalloc long[] { 1, 2, 4, 4 };
            using Tensor img = Tensor.Ones(imgShape).Unwrap();
            using Tensor flipped = pipe.Apply(img).Unwrap();
            Assert.Equal((nuint)32, flipped.Numel().Unwrap());

            // Audio
            Assert.Equal(42u, SynopAudio.Catalog().Unwrap().PubUseSymbolCount);
            float[] wave = new float[1600];
            for (int i = 0; i < wave.Length; i++)
                wave[i] = MathF.Sin(2f * MathF.PI * 440f * i / 16000f);
            using Tensor mel = SynopAudio.LogMelSpectrogram(wave, 16000.0, 256, 128, 32, 1e-10f).Unwrap();
            Assert.True(mel.Numel().Unwrap() > 0);
            using ConformerBlock conf = ConformerBlock.Create(16, 2, 32, 5, 42UL).Unwrap();
            using Tensor seqIn = Tensor.Ones(new long[] { 4, 16 }).Unwrap();
            using Tensor confOut = conf.Forward(seqIn).Unwrap();
            Assert.Equal((nuint)64, confOut.Numel().Unwrap());
            using FsqQuantizer fsq = FsqQuantizer.Create(new uint[] { 5u, 5u, 5u }).Unwrap();

            // 3D
            Assert.Equal(13u, SynopThreeD.Catalog().Unwrap().PubUseSymbolCount);
            CameraIntrinsics cam = SynopThreeD.CameraIntrinsicsIdentity(8, 8, 16f).Unwrap();
            using GaussianSplat3dScene scene = GaussianSplat3dScene.Create(12, 42UL).Unwrap();
            using GaussianSplatRenderResult ren = scene.RenderCamera(cam).Unwrap();
            Assert.Equal((nuint)(8 * 8 * 3), ren.Image.Numel().Unwrap());
            HashGridConfig hcfg = SynopThreeD.HashGridConfigDefault().Unwrap();
            using InstantNgpNerfModel nerf = InstantNgpNerfModel.Create(hcfg, 16, 42UL).Unwrap();
            using PointNet2SetAbstraction pn2 = PointNet2SetAbstraction.Create(4, 0.5f, 4, 3, 2, 8, 8, 42UL).Unwrap();

            // Inspect
            Assert.Equal(53u, InspectOps.RuntimeCatalog().Unwrap().ExportedSymbolCount);
            using Tensor mat = Tensor.FromF32Finite(
                new float[] { 1f, 2f, 3f, 4f, 1f, 0.5f, -1f, 3f, 2f, 0.5f, -2f, 4f },
                new long[] { 4, 3 }).Unwrap();
            NonFiniteCounts nf = InspectOps.ScanNonFinite(mat).Unwrap();
            Assert.Equal(0UL, nf.NanCount);
            Assert.Equal(0UL, nf.InfCount);
            double cka = InspectOps.LinearCka(mat, mat).Unwrap();
            Assert.InRange(Math.Abs(cka - 1.0), 0.0, 1e-4);

            using ActivationDistributionProbe probe = ActivationDistributionProbe.Create().Unwrap();
            probe.ObserveActivation(1u, mat).Unwrap();
            ActivationStatsInfo stats = probe.FinalizePath(1u).Unwrap();
            Assert.True(stats.Count > 0);
            using ActiveSessionRegistry reg = ActiveSessionRegistry.Create().Unwrap();
            Assert.True(reg.IsDetached().Unwrap());
            using ProbeSession sess = reg.AttachGlobal().Unwrap();
            Assert.True(sess.IsValid);
        }
    }
}
