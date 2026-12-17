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
            Assert.Equal(53u, DistRuntime.RuntimeCatalog().Unwrap().PubUseSymbolCount);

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
