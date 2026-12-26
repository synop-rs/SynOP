using System;
using System.Runtime.CompilerServices;
using SynOP.Foundation;
using SynOP.Hal;
using SynOP.Native;
using SynOP.Safety;
using Xunit;

namespace SynOP.Tests
{
    public sealed class Stage1FoundationHalTests
    {
        [Fact]
        public void All25FoundationAndHalPodSizesMatchC99StaticAsserts()
        {
            // Foundation: synop-dtype (9 PODs)
            Assert.Equal(112, Unsafe.SizeOf<SynopDTypeInfoNative>());
            Assert.Equal(64, Unsafe.SizeOf<SynopFloatSpecInfoNative>());
            Assert.Equal(96, Unsafe.SizeOf<SynopFloatSpecLimitsInfoNative>());
            Assert.Equal(108, Unsafe.SizeOf<SynopQuantBlockSpecInfoNative>());
            Assert.Equal(72, Unsafe.SizeOf<SynopQuantSliceVerdictNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopNvfp4TwoLevelScalesNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopComplex128PairNative>());
            Assert.Equal(104, Unsafe.SizeOf<SynopRngDomainsNative>());
            Assert.Equal(52, Unsafe.SizeOf<SynopDTypeCodecCatalogNative>());

            // Foundation: synop-opschema (6 PODs)
            Assert.Equal(592, Unsafe.SizeOf<SynopOpDescriptorInfoNative>());
            Assert.Equal(208, Unsafe.SizeOf<SynopOpNumericPolicyInfoNative>());
            Assert.Equal(1056, Unsafe.SizeOf<SynopOpDetailsInfoNative>());
            Assert.Equal(136, Unsafe.SizeOf<SynopInferredTensorMetaNative>());
            Assert.Equal(132, Unsafe.SizeOf<SynopCompileContextCheckNative>());
            Assert.Equal(36, Unsafe.SizeOf<SynopOpSchemaSlotCatalogNative>());

            // Layer 0: synop-hal (10 PODs)
            Assert.Equal(120, Unsafe.SizeOf<SynopGpuArchProfileInfoNative>());
            Assert.Equal(124, Unsafe.SizeOf<SynopNvrtcTargetInfoNative>());
            Assert.Equal(72, Unsafe.SizeOf<SynopCpuIsaInfoNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopForkEpochInfoNative>());
            Assert.Equal(40, Unsafe.SizeOf<SynopLaunchGridInfoNative>());
            Assert.Equal(320, Unsafe.SizeOf<SynopDeviceInfoNative>());
            Assert.Equal(88, Unsafe.SizeOf<SynopSlabProbeInfoNative>());
            Assert.Equal(12, Unsafe.SizeOf<SynopWxCodeBufferInfoNative>());
            Assert.Equal(16, Unsafe.SizeOf<SynopPjrtBufferTypesNative>());
            Assert.Equal(56, Unsafe.SizeOf<SynopHalAbiCatalogNative>());
        }

        [Fact]
        public void FoundationDTypeQuantBitPackedAndPhiloxRng()
        {
            Assert.Equal((nuint)34, DType.Count());
            string[] allNames = DType.AllNames().Unwrap();
            Assert.Equal(34, allNames.Length);
            Assert.Contains("float32", allNames);
            Assert.Contains("bfloat16", allNames);

            DTypeInfo f32Info = DType.Info("f32").Unwrap();
            Assert.Equal(4u, f32Info.ByteSize);
            Assert.True(f32Info.IsFloating);

            float rt = DType.SoftFloatRoundtripF32("bf16", 1.5f).Unwrap();
            Assert.Equal(1.5f, rt, 3);

            Assert.Equal((nuint)26, DType.QuantSchemeCount());
            float[] block = new float[32];
            for (int i = 0; i < 32; i++) block[i] = (i - 16) * 0.1f;
            QuantizedBlock qb = DType.QuantizeBlockF32("gguf_q4_0", block).Unwrap();
            float[] deq = DType.DequantizeBlockF32("gguf_q4_0", qb.Data, qb.Scales, 32).Unwrap();
            Assert.Equal(32, deq.Length);
            Assert.InRange(Math.Abs(deq[26] - block[26]), 0f, 0.25f);

            // BitPacked1 + Zero-GC PhiloxRng
            ReadOnlySpan<float> spikes = stackalloc float[] { 0f, 1f, 0f, 1f, 1f, 0f, 0f, 1f };
            BitPackedResult packed = DType.PackBitPacked1(spikes, 0.5f).Unwrap();
            float[] unpacked = DType.UnpackBitPacked1(packed.Words, 8).Unwrap();
            Assert.Equal(1f, unpacked[1]);
            Assert.Equal(0f, unpacked[2]);

            using PhiloxRng rng = PhiloxRng.Create(42UL, 0UL).Unwrap();
            using PhiloxRng forked = rng.Fork(7UL).Unwrap();
            Span<float> normals = stackalloc float[16];
            forked.NextNormalF32Fill(normals).Unwrap();
            for (int i = 0; i < normals.Length; i++)
            {
                Assert.True(float.IsFinite(normals[i]));
            }

            DTypeCodecCatalog cat = DType.CodecCatalog().Unwrap();
            Assert.Equal(18u, cat.GgufQ4_0BlockBytes);
            Assert.Equal(8u, cat.Complex64Bytes);
        }

        [Fact]
        public void FoundationOpSchemaLiveIntrospectionAndMetaInference()
        {
            Assert.Equal((nuint)63, OpSchema.TotalDefinedCoreOps());
            OpDescriptorInfo mm = OpSchema.GetOpByName("matmul").Unwrap();
            Assert.Equal(2u, mm.ArityIn);
            Assert.Equal(1u, mm.ArityOut);

            OpNumericPolicyInfo pol = OpSchema.GetNumericPolicy(mm.Opcode).Unwrap();
            Assert.False(string.IsNullOrEmpty(pol.FwdAccumDType));

            InferredTensorMeta[] metas = OpSchema.InferCoreOpMeta(
                mm.Opcode,
                new long[][] { new long[] { 2, 3 }, new long[] { 3, 4 } },
                new string[] { "f32", "f32" }).Unwrap();
            Assert.Single(metas);
            Assert.Equal(new long[] { 2, 4 }, metas[0].Dims);

            OpSchemaSlotCatalog cat = OpSchema.SlotCatalog().Unwrap();
            Assert.Equal(63u, cat.CoreOpTableLen);
        }

        [Fact]
        public void Layer0HalProfilesBlisGemmWxAndHandles()
        {
            GpuArchProfileInfo sm90 = SynopHal.GpuProfileFromSm(9, 0).Unwrap();
            GpuArchProfileInfo sm100 = SynopHal.GpuProfileFromSm(10, 0).Unwrap();
            GpuArchProfileInfo sm120 = SynopHal.GpuProfileFromSm(12, 0).Unwrap();
            Assert.True(sm90.SupportsWgmma && !sm90.SupportsTcgen05Tmem);
            Assert.True(sm100.SupportsTcgen05Tmem);
            Assert.True(sm120.SupportsSm120BlockScaledMma && !sm120.SupportsTcgen05Tmem);

            CpuIsaInfo isa = SynopHal.ProbeCpuIsa().Unwrap();
            Assert.True(isa.VectorWidthBytes >= 16u);
            Assert.True(SynopHal.OsPageSize() >= 4096UL);

            // BLIS GEMM: [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
            ReadOnlySpan<float> a = stackalloc float[] { 1f, 2f, 3f, 4f };
            ReadOnlySpan<float> b = stackalloc float[] { 5f, 6f, 7f, 8f };
            Span<float> c = stackalloc float[4];
            SynopHal.BlisGemmF32(2, 2, 2, 1f, a, b, 0f, c).Unwrap();
            Assert.Equal(19f, c[0], 3);
            Assert.Equal(50f, c[3], 3);

            WxCodeBufferInfo wx = SynopHal.ProbeWxCodeBuffer().Unwrap();
            Assert.True(wx.IsSealedExec && wx.MappedLen >= 4096u);

            using WorkStealingDeque dq = WorkStealingDeque.Create(16).Unwrap();
            dq.PushLocal(101UL).Unwrap();
            dq.PushLocal(202UL).Unwrap();
            Assert.Equal(101UL, dq.Steal().Unwrap());
            Assert.Equal(202UL, dq.PopLocal().Unwrap());

            using NumaSlabAllocator slab = NumaSlabAllocator.Create(0).Unwrap();
            SlabProbeInfo sp = slab.ProbeAllocate(4096).Unwrap();
            Assert.Equal(4096UL, sp.ByteLen);

            HalAbiCatalog cat = SynopHal.AbiCatalog().Unwrap();
            Assert.Equal(149u, cat.PubUseSymbolCount);
        }
    }
}
