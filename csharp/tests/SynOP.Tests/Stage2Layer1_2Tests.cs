using System;
using System.Runtime.CompilerServices;
using SynOP.Compute;
using SynOP.Core;
using SynOP.Dist;
using SynOP.Graph;
using SynOP.Io;
using SynOP.Linalg;
using SynOP.Native;
using Xunit;

namespace SynOP.Tests
{
    public sealed class Stage2Layer1_2Tests
    {
        [Fact]
        public void All19Stage2PodSizesMatchC99StaticAsserts()
        {
            // Compute (4 PODs)
            Assert.Equal(136, Unsafe.SizeOf<SynopFlashAttnReceiptNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopAelifParamsNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopComplex64Native>());
            Assert.Equal(48, Unsafe.SizeOf<SynopComputeKernelCatalogNative>());

            // Dist (1 POD)
            Assert.Equal(28, Unsafe.SizeOf<SynopDistRuntimeCatalogNative>());

            // Graph (5 PODs)
            Assert.Equal(24, Unsafe.SizeOf<SynopPassReportNative>());
            Assert.Equal(20, Unsafe.SizeOf<SynopGeneralFusionReportNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopSymBindingNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopSymBoundsNative>());
            Assert.Equal(128, Unsafe.SizeOf<SynopGraphCompilerCatalogNative>());

            // Tensor / Linalg (6 PODs)
            Assert.Equal(184, Unsafe.SizeOf<SynopTensorMetaInfoNative>());
            Assert.Equal(24, Unsafe.SizeOf<SynopLinalgTelemetryInfoNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopSlogdetResultNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopKrylovStatsNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopRadiusNeighborNative>());
            Assert.Equal(48, Unsafe.SizeOf<SynopTensorBackendCatalogNative>());

            // IO (3 PODs)
            Assert.Equal(36, Unsafe.SizeOf<SynopGgmlConstantsNative>());
            Assert.Equal(288, Unsafe.SizeOf<SynopGgufTensorInfoNative>());
            Assert.Equal(60, Unsafe.SizeOf<SynopIoFormatCatalogNative>());
        }

        [Fact]
        public void Layer1ComputeGeneratorBroadcastCastGatherLionAndBackward()
        {
            ReadOnlySpan<long> dims2x2 = stackalloc long[] { 2, 2 };
            using Generator gen = Generator.Create(42UL).Unwrap();
            using Generator forked = gen.Fork(9UL).Unwrap();
            using Tensor r = forked.RandnF32(dims2x2).Unwrap();
            r.AssertFinite().Unwrap();

            ReadOnlySpan<float> aData = stackalloc float[] { 1f, 2f, 3f, 4f };
            ReadOnlySpan<float> bData = stackalloc float[] { 10f, 20f };
            ReadOnlySpan<long> dims1x2 = stackalloc long[] { 1, 2 };
            using Tensor a = Tensor.FromF32Finite(aData, dims2x2).Unwrap();
            using Tensor b = Tensor.FromF32Finite(bData, dims1x2).Unwrap();

            using Tensor bcast = SynopCompute.BinaryBroadcast(a, b, BinaryOp.Add).Unwrap();
            float[] bv = bcast.ToF32Array().Unwrap();
            Assert.Equal(11f, bv[0], 3);
            Assert.Equal(24f, bv[3], 3);

            // BF16 cast roundtrip
            using Tensor bf16 = SynopCompute.CastF32ToBf16(a).Unwrap();
            using Tensor f32Back = SynopCompute.CastBf16ToF32(bf16).Unwrap();
            Assert.Equal(4, f32Back.ToF32Array().Unwrap().Length);

            // Gather with U32 indices
            ReadOnlySpan<long> idxDims = stackalloc long[] { 2, 1 };
            ReadOnlySpan<uint> idxVals = stackalloc uint[] { 1u, 0u };
            using Tensor idx = SynopCompute.TensorFromU32(idxVals, idxDims).Unwrap();
            using Tensor gathered = SynopCompute.GatherDim(a, 1, idx).Unwrap();
            Assert.Equal((nuint)2, gathered.Numel().Unwrap());

            // Lion fused optimizer step + Softmax backward
            using Tensor pLion = a.Clone().Unwrap();
            using Tensor gLion = Tensor.Ones(dims2x2).Unwrap();
            using Tensor mLion = Tensor.Zeros(dims2x2).Unwrap();
            SynopCompute.LionFusedStep(pLion, gLion, mLion, 0.01f).Unwrap();

            using Tensor sm = a.Softmax().Unwrap();
            using Tensor dx = SynopCompute.SoftmaxBwd(gLion, sm).Unwrap();
            dx.AssertFinite().Unwrap();

            ComputeKernelCatalog cat = SynopCompute.KernelCatalog().Unwrap();
            Assert.True(cat.PubUseSymbolCount >= 331u);
        }

        [Fact]
        public void Layer1ComputeFp8FusedDecodeGgufAndGroupInt4Live()
        {
            long[] dims2x256 = new long[] { 2, 256 };
            float[] wData = new float[512];
            float[] xData = new float[512];
            for (int i = 0; i < 512; i++)
            {
                wData[i] = ((i % 37) - 18) * 0.05f;
                xData[i] = ((i % 19) - 9) * 0.03f;
            }
            float[] biasData = new float[] { 0.25f, -0.5f };
            long[] dims2 = new long[] { 2 };
            float[] ones256 = new float[256];
            for (int i = 0; i < 256; i++) ones256[i] = 1.0f;
            long[] dims256 = new long[] { 256 };

            using Tensor w = Tensor.FromF32Finite(wData, dims2x256).Unwrap();
            using Tensor x = Tensor.FromF32Finite(xData, dims2x256).Unwrap();
            using Tensor bias = Tensor.FromF32Finite(biasData, dims2).Unwrap();
            using Tensor gamma = Tensor.FromF32Finite(ones256, dims256).Unwrap();

            // 1-2. FP8 E4M3 quantize (per-channel & per-tensor) + scaled linear (with & without bias)
            using (Fp8QuantizedWeight qFp8 = SynopCompute.QuantizeFp8E4M3(w, perChannel: true).Unwrap())
            using (Tensor yNoBias = SynopCompute.Fp8ScaledLinear(x, qFp8.WeightFp8, qFp8.Scale, isE5m2: false).Unwrap())
            using (Tensor yBias = SynopCompute.Fp8ScaledLinear(x, qFp8.WeightFp8, qFp8.Scale, isE5m2: false, bias: bias).Unwrap())
            {
                yNoBias.AssertFinite().Unwrap();
                yBias.AssertFinite().Unwrap();
                float[] v0 = yNoBias.ToF32Array().Unwrap();
                float[] v1 = yBias.ToF32Array().Unwrap();
                Assert.Equal(4, v0.Length);
                Assert.InRange(Math.Abs((v1[0] - v0[0]) - 0.25f), 0f, 1e-4f);
                Assert.InRange(Math.Abs((v1[1] - v0[1]) - (-0.5f)), 0f, 1e-4f);
            }
            using (Fp8QuantizedWeight qFp8Tensor = SynopCompute.QuantizeFp8E4M3(w, perChannel: false).Unwrap())
            {
                Assert.Equal((nuint)1, qFp8Tensor.Scale.Numel().Unwrap());
            }

            // 3. Fused Residual + RMSNorm
            using (FusedResidualRmsNormOutput fusedNorm = SynopCompute.FusedResidualRmsNorm(x, w, gamma, 1e-6f).Unwrap())
            {
                fusedNorm.Residual.AssertFinite().Unwrap();
                fusedNorm.Normed.AssertFinite().Unwrap();
                float[] resArr = fusedNorm.Residual.ToF32Array().Unwrap();
                Assert.InRange(Math.Abs(resArr[0] - (xData[0] + wData[0])), 0f, 1e-5f);
            }

            // 4. Fused SiLU-Mul
            using (Tensor siluMul = SynopCompute.FusedSiluMul(x, w).Unwrap())
            {
                siluMul.AssertFinite().Unwrap();
                float[] sm = siluMul.ToF32Array().Unwrap();
                float expected0 = (xData[0] / (1.0f + (float)Math.Exp(-xData[0]))) * wData[0];
                Assert.InRange(Math.Abs(sm[0] - expected0), 0f, 1e-5f);
            }

            // 5-7 & 10. GGUF Q4_K & Q8_0 pack + dequantize + linear
            using (Tensor rawQ4k = SynopCompute.GgufPackQ4K(w).Unwrap())
            using (Tensor rawQ80 = SynopCompute.GgufPackQ8_0(w).Unwrap())
            using (Tensor dqQ80 = SynopCompute.GgufDequantize(rawQ80, 2, 256, GgufScheme.Q8_0).Unwrap())
            using (Tensor dqQ4k = SynopCompute.GgufDequantize(rawQ4k, 2, 256, GgufScheme.Q4_K).Unwrap())
            using (Tensor yQ4k = SynopCompute.GgufLinear(x, rawQ4k, 2, 256, GgufScheme.Q4_K).Unwrap())
            using (Tensor yQ80Bias = SynopCompute.GgufLinear(x, rawQ80, 2, 256, GgufScheme.Q8_0, bias).Unwrap())
            {
                dqQ80.AssertFinite().Unwrap();
                dqQ4k.AssertFinite().Unwrap();
                yQ4k.AssertFinite().Unwrap();
                yQ80Bias.AssertFinite().Unwrap();
                Assert.Equal((nuint)512, dqQ80.Numel().Unwrap());
                Assert.Equal((nuint)512, dqQ4k.Numel().Unwrap());
                Assert.Equal((nuint)4, yQ4k.Numel().Unwrap());
                Assert.Equal((nuint)4, yQ80Bias.Numel().Unwrap());
            }

            // 8-9. Group-INT4 pack (asymmetric & symmetric) + linear
            using (GroupInt4PackedWeight asym = SynopCompute.GroupInt4Pack(w, groupSize: 64, symmetric: false).Unwrap())
            {
                Assert.NotNull(asym.QZeros);
                using Tensor yAsym = SynopCompute.GroupInt4Linear(x, asym.QWeight, asym.Scales, asym.QZeros, 64, bias).Unwrap();
                yAsym.AssertFinite().Unwrap();
                Assert.Equal((nuint)4, yAsym.Numel().Unwrap());
            }
            using (GroupInt4PackedWeight sym = SynopCompute.GroupInt4Pack(w, groupSize: 64, symmetric: true).Unwrap())
            {
                Assert.Null(sym.QZeros);
                using Tensor ySym = SynopCompute.GroupInt4Linear(x, sym.QWeight, sym.Scales, null, 64).Unwrap();
                ySym.AssertFinite().Unwrap();
                Assert.Equal((nuint)4, ySym.Numel().Unwrap());
            }

            // Zero-exception null guard check
            Assert.True(SynopCompute.FusedSiluMul(null!, w).IsErr);
        }

        [Fact]
        public void Layer1GdpAdaLnAndAdaptiveDeltaWorkLive()
        {
            // 1. Householder Gated DeltaProduct (GDP) recurrence with n_h = 3
            const long bSz = 1, sLen = 2, nH = 3, hK = 1, hV = 2, dK = 2, dV = 2;
            float[] qData = new float[bSz * sLen * hK * dK];
            for (int i = 0; i < qData.Length; i++) qData[i] = 0.25f * (i + 1);
            float[] kData = new float[bSz * sLen * nH * hK * dK];
            for (int i = 0; i < kData.Length; i++) kData[i] = 0.15f * ((i % 7) - 3);
            float[] vData = new float[bSz * sLen * nH * hV * dV];
            for (int i = 0; i < vData.Length; i++) vData[i] = 0.2f * ((i % 5) - 2);
            float[] aData = new float[] { 0.1f, -0.2f, 0.3f, -0.1f };
            float[] bData = new float[bSz * sLen * nH * hV];
            for (int i = 0; i < bData.Length; i++) bData[i] = -0.4f + 0.15f * i;
            float[] aLogData = new float[] { -0.5f, -0.3f };
            float[] dtBiasData = new float[] { 0.05f, -0.05f };

            long[] stateDims = new long[] { bSz, hV, dK, dV };
            using Tensor q = Tensor.FromF32Finite(qData, new long[] { bSz, sLen, hK, dK }).Unwrap();
            using Tensor k = Tensor.FromF32Finite(kData, new long[] { bSz, sLen, nH, hK, dK }).Unwrap();
            using Tensor v = Tensor.FromF32Finite(vData, new long[] { bSz, sLen, nH, hV, dV }).Unwrap();
            using Tensor a = Tensor.FromF32Finite(aData, new long[] { bSz, sLen, hV }).Unwrap();
            using Tensor b = Tensor.FromF32Finite(bData, new long[] { bSz, sLen, nH, hV }).Unwrap();
            using Tensor aLog = Tensor.FromF32Finite(aLogData, new long[] { hV }).Unwrap();
            using Tensor dtBias = Tensor.FromF32Finite(dtBiasData, new long[] { hV }).Unwrap();
            using Tensor statePos = Tensor.Zeros(stateDims).Unwrap();
            using Tensor stateNeg = Tensor.Zeros(stateDims).Unwrap();

            using Tensor outPos = SynopCompute.GatedDeltaProductRecurrence(
                q, k, v, a, b, aLog, dtBias, allowNegEigval: false, statePos).Unwrap();
            using Tensor outNeg = SynopCompute.GatedDeltaProductRecurrence(
                q, k, v, a, b, aLog, dtBias, allowNegEigval: true, stateNeg).Unwrap();

            outPos.AssertFinite().Unwrap();
            outNeg.AssertFinite().Unwrap();
            float[] yPos = outPos.ToF32Array().Unwrap();
            float[] yNeg = outNeg.ToF32Array().Unwrap();
            float[] sPos = statePos.ToF32Array().Unwrap();
            float[] sNeg = stateNeg.ToF32Array().Unwrap();
            Assert.Equal((int)(bSz * sLen * hV * dV), yPos.Length);
            Assert.Equal(yPos.Length, yNeg.Length);

            bool sPosNonZero = false;
            bool sNegNonZero = false;
            for (int i = 0; i < sPos.Length; i++)
            {
                if (MathF.Abs(sPos[i]) > 1e-6f) sPosNonZero = true;
                if (MathF.Abs(sNeg[i]) > 1e-6f) sNegNonZero = true;
            }
            Assert.True(sPosNonZero);
            Assert.True(sNegNonZero);

            bool eigvalDiff = false;
            for (int i = 0; i < yPos.Length; i++)
            {
                if (MathF.Abs(yPos[i] - yNeg[i]) > 1e-5f) eigvalDiff = true;
            }
            Assert.True(eigvalDiff);

            // Alias & null rejection
            Assert.True(SynopCompute.GatedDeltaProductRecurrence(
                q, k, v, a, b, aLog, dtBias, false, q).IsErr);
            Assert.True(SynopCompute.GatedDeltaProductRecurrence(
                null!, k, v, a, b, aLog, dtBias, false, statePos).IsErr);

            // 2. AdaLN-RMSNorm identity & nonzero modulation
            float[] xData = new float[] { 1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 1.5f, -0.5f, 2.5f };
            float[] wData = new float[] { 1.0f, 0.5f, 1.5f, 2.0f };
            float[] zero4 = new float[] { 0.0f, 0.0f, 0.0f, 0.0f };
            float[] scData = new float[] { 0.2f, -0.1f, 0.5f, 0.0f };
            float[] shData = new float[] { 0.1f, -0.2f, 0.3f, -0.4f };

            using Tensor x = Tensor.FromF32Finite(xData, new long[] { 2, 4 }).Unwrap();
            using Tensor w = Tensor.FromF32Finite(wData, new long[] { 4 }).Unwrap();
            using Tensor z4 = Tensor.FromF32Finite(zero4, new long[] { 4 }).Unwrap();
            using Tensor sc = Tensor.FromF32Finite(scData, new long[] { 4 }).Unwrap();
            using Tensor sh = Tensor.FromF32Finite(shData, new long[] { 4 }).Unwrap();

            using RmsNormOutput rmsOut = SynopCompute.RmsNorm(x, w, 1e-6f).Unwrap();
            using Tensor yId = SynopCompute.AdaLnRmsNorm(x, w, z4, z4, 1e-6f).Unwrap();
            using Tensor yMod = SynopCompute.AdaLnRmsNorm(x, w, sc, sh, 1e-6f).Unwrap();

            float[] vRms = rmsOut.Y.ToF32Array().Unwrap();
            float[] vId = yId.ToF32Array().Unwrap();
            float[] vMod = yMod.ToF32Array().Unwrap();
            for (int i = 0; i < 8; i++)
            {
                Assert.InRange(MathF.Abs(vRms[i] - vId[i]), 0f, 1e-6f);
                float expected = vRms[i] * (1.0f + scData[i % 4]) + shData[i % 4];
                Assert.InRange(MathF.Abs(vMod[i] - expected), 0f, 1e-5f);
            }
            Assert.True(SynopCompute.AdaLnRmsNorm(x, w, sc, sh, -1e-5f).IsErr);
            Assert.True(SynopCompute.AdaLnRmsNorm(x, w, sc, sh, float.NaN).IsErr);

            // 3. Adaptive-Delta gated state update exact formula
            float[] stateV = new float[] { 1.0f, -0.5f, 2.0f, 0.25f, -1.0f, 0.75f };
            float[] propV = new float[] { 3.0f, 1.5f, -2.0f, 2.25f, 1.0f, -0.25f };
            float[] gateV = new float[] { 0.0f, 1.0f };
            float[] alphaV = new float[] { 0.5f, -0.25f, 1.2f };

            using Tensor sT = Tensor.FromF32Finite(stateV, new long[] { 2, 3 }).Unwrap();
            using Tensor pT = Tensor.FromF32Finite(propV, new long[] { 2, 3 }).Unwrap();
            using Tensor gT = Tensor.FromF32Finite(gateV, new long[] { 2, 1 }).Unwrap();
            using Tensor aT = Tensor.FromF32Finite(alphaV, new long[] { 3 }).Unwrap();
            using Tensor updated = SynopCompute.AdaptiveDeltaStateUpdate(sT, pT, gT, aT).Unwrap();

            float[] uVals = updated.ToF32Array().Unwrap();
            for (int row = 0; row < 2; row++)
            {
                float sig = 1.0f / (1.0f + MathF.Exp(-gateV[row]));
                for (int col = 0; col < 3; col++)
                {
                    int idx = row * 3 + col;
                    float sp = MathF.Log(1.0f + MathF.Exp(alphaV[col]));
                    float expected = stateV[idx] + sig * sp * (propV[idx] - stateV[idx]);
                    Assert.InRange(MathF.Abs(uVals[idx] - expected), 0f, 1e-5f);
                }
            }
            Assert.True(SynopCompute.AdaptiveDeltaStateUpdate(null!, pT, gT, aT).IsErr);
        }

        [Fact]
        public void Layer1_5DistAndLayer1_2GraphCompilerAndJit()
        {
            using DeviceMesh mesh = DeviceMesh.Create(new uint[] { 2u }, new[] { "tp" }).Unwrap();
            Assert.Equal((nuint)2, mesh.WorldSize().Unwrap());
            using Placement shard0 = Placement.Shard(0).Unwrap();
            ReadOnlySpan<float> fullData = stackalloc float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f };
            ReadOnlySpan<long> dims4x2 = stackalloc long[] { 4, 2 };
            using Tensor full = Tensor.FromF32Finite(fullData, dims4x2).Unwrap();
            using DTensor dt = DTensor.Distribute(mesh, full, new[] { shard0 }).Unwrap();
            Assert.Equal((nuint)2, dt.ShardCount().Unwrap());
            Assert.Equal(82u, DistRuntime.RuntimeCatalog().Unwrap().PubUseSymbolCount);

            // Graph builder + optimize + AOT roundtrip + TieredJitEngine
            using GraphBuilder gb = GraphBuilder.Create().Unwrap();
            uint v0 = gb.Input(new long[] { 4 }).Unwrap();
            uint v1 = gb.Input(new long[] { 4 }).Unwrap();
            uint v2 = gb.Add(v0, v1).Unwrap();
            gb.SetOutputs(new uint[] { v2 }).Unwrap();
            using IrGraph g = gb.Build().Unwrap();
            PassReport rep = g.Optimize().Unwrap();
            Assert.True(rep.OptLiveOps >= 1u);

            byte[] aotBytes = g.SaveAotBytes().Unwrap();
            using IrGraph reloaded = IrGraph.LoadAotBytes(aotBytes).Unwrap();
            Assert.Equal(g.NumNodes().Unwrap(), reloaded.NumNodes().Unwrap());

            using TieredJitEngine jit = TieredJitEngine.Create(g, 2, 8).Unwrap();
            float[] outJit = jit.RunF32(new[] { new float[] { 1f, 2f, 3f, 4f }, new float[] { 5f, 6f, 7f, 8f } }, 4).Unwrap();
            Assert.Equal(6f, outJit[0], 3);
            Assert.Equal(12f, outJit[3], 3);

            Assert.Equal(59u, GraphCompiler.CompilerCatalog().Unwrap().PubUseSymbolCount);
        }

        [Fact]
        public void Layer2LinalgSparseAndSafetensorsGgufIo()
        {
            ReadOnlySpan<long> dims2x2 = stackalloc long[] { 2, 2 };
            ReadOnlySpan<float> spdData = stackalloc float[] { 4f, 1f, 1f, 3f };
            using Tensor spd = Tensor.FromF32Finite(spdData, dims2x2).Unwrap();
            using Tensor chol = SynopLinalg.Cholesky(spd).Unwrap();
            chol.AssertFinite().Unwrap();
            double det = SynopLinalg.Det(spd).Unwrap();
            Assert.InRange(Math.Abs(det - 11.0), 0.0, 1e-3);

            using CsrMatrix csr = CsrMatrix.FromDense(spd).Unwrap();
            Assert.Equal((nuint)4, csr.Nnz().Unwrap());
            using Tensor spmm = csr.SpMM(spd).Unwrap();
            spmm.AssertFinite().Unwrap();
            Assert.Equal(45u, SynopLinalg.BackendCatalog().Unwrap().PubUseSymbolCount);

            // Safetensors roundtrip
            byte[] stBytes = SynopIo.SerializeSafetensors(new[] { "w" }, new[] { spd }).Unwrap();
            using SafetensorsBundle bundle = SynopIo.DeserializeSafetensors(stBytes).Unwrap();
            Assert.Equal((nuint)1, bundle.Len().Unwrap());
            using Tensor loadedW = bundle.GetTensor("w").Unwrap();
            Assert.Equal((nuint)4, loadedW.Numel().Unwrap());

            // GGUF v3 roundtrip
            using GgufWriter gw = GgufWriter.Create().Unwrap();
            gw.AddMetaStr("general.architecture", "llama").Unwrap();
            gw.AddDenseTensor("blk.0.w", spd).Unwrap();
            byte[] gBytes = gw.FinishBytes().Unwrap();
            using GgufFile gf = GgufFile.Parse(gBytes).Unwrap();
            Assert.Equal(3u, gf.Version().Unwrap());
            Assert.Equal((nuint)1, gf.TensorCount().Unwrap());
            Assert.Equal(29u, SynopIo.FormatCatalog().Unwrap().PubUseSymbolCount);
        }
    }
}
