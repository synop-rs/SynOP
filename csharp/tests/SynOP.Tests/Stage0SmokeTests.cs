using System;
using System.Runtime.CompilerServices;
using SynOP;
using SynOP.Core;
using SynOP.Generated;
using SynOP.Native;
using SynOP.Safety;
using Xunit;

namespace SynOP.Tests
{
    public sealed class Stage0SmokeTests
    {
        [Fact]
        public void SsotMetadataAndPodSizesMatchRustAbi()
        {
            Assert.Equal("0.0.1", SynopRuntime.Version());
            Assert.Equal(SynopOpSchemaConstants.SchemaAbiVersion, SynopRuntime.AbiVersion());
            Assert.Equal(SynopOpSchemaConstants.CoreOpCount, SynopRuntime.CoreOpCount());
            Assert.Equal(63u, SynopRuntime.CoreOpCount());
            Assert.Equal(63, SynopOpSchemaConstants.CoreOps.Length);

            SynopResult<string[]> backends = SynopRuntime.TargetBackends();
            Assert.True(backends.IsOk);
            Assert.Contains("cpu", backends.Value);
            Assert.Contains("cuda", backends.Value);

            // Exact blittable struct size proofs matching C99 SYNOP_STATIC_ASSERT
            Assert.Equal(4, Unsafe.SizeOf<FiniteF32>());
            Assert.Equal(8, Unsafe.SizeOf<FiniteF64>());
            Assert.Equal(4, Unsafe.SizeOf<PositiveF32>());
            Assert.Equal(4, Unsafe.SizeOf<NonNegativeF32>());
            Assert.Equal(4, Unsafe.SizeOf<UnitIntervalF32>());
            Assert.Equal(4, Unsafe.SizeOf<LogProbF32>());
            Assert.Equal(8, Unsafe.SizeOf<DeviceAddr>());
            Assert.Equal(12, Unsafe.SizeOf<SynopNumericStatusInfoNative>());
            Assert.Equal(40, Unsafe.SizeOf<SynopGrpoLossResultNative>());
        }

        [Fact]
        public void DomainScalarsSliceValidatorsAndPanicFirewallTls()
        {
            Assert.True(FiniteF32.TryNew(-2.5f).IsOk);
            SynopResult<FiniteF32> badF32 = FiniteF32.TryNew(float.NaN);
            Assert.True(badF32.IsErr);
            Assert.Equal(SynopStatus.ErrNonFinite, badF32.Error.Code);
            Assert.Equal(SynopStatus.ErrNonFinite, SynopSafety.LastErrorCode());

            SynopSafety.ClearLastError();
            Assert.Equal(SynopStatus.Ok, SynopSafety.LastErrorCode());

            Assert.True(FiniteF64.TryNew(3.141592653589793).IsOk);
            Assert.True(FiniteF64.TryNew(double.PositiveInfinity).IsErr);

            Assert.True(PositiveF32.TryNew(1e-3f).IsOk);
            Assert.True(PositiveF32.TryNew(0.0f).IsErr);
            Assert.True(NonNegativeF32.TryNew(0.0f).IsOk);
            Assert.True(NonNegativeF32.TryNew(-0.1f).IsErr);
            Assert.True(UnitIntervalF32.TryNew(0.5f).IsOk);
            Assert.True(UnitIntervalF32.TryNew(1.1f).IsErr);
            Assert.True(LogProbF32.TryNew(-0.25f).IsOk);
            Assert.True(LogProbF32.TryNew(0.1f).IsErr);

            Assert.True(DeviceAddr.TryNew(0x1000UL).IsOk);
            SynopResult<DeviceAddr> nullAddr = DeviceAddr.TryNew(0UL);
            Assert.True(nullAddr.IsErr);
            Assert.Equal(SynopStatus.ErrNullPointer, nullAddr.Error.Code);

            ReadOnlySpan<float> okF32 = stackalloc float[] { 1f, -2f, 3f };
            Assert.True(SynopSafety.ValidateF32Slice(okF32, out _).IsOk);
            ReadOnlySpan<double> badF64 = stackalloc double[] { 1.0, double.NaN };
            SynopUnitResult badSlice = SynopSafety.ValidateF64Slice(badF64, out nuint badIdx);
            Assert.True(badSlice.IsErr);
            Assert.Equal((nuint)1, badIdx);

            Assert.True(SynopSafety.ClearNumericStatus().IsOk);
            SynopResult<NumericStatusSnapshot> snap = SynopSafety.GetNumericStatusSnapshot();
            Assert.True(snap.IsOk);
            Assert.True(snap.Value.IsClean);
        }

        [Fact]
        public void TensorZeroGcSpanOpsAndTypedTensorPhantomTypestate()
        {
            ReadOnlySpan<long> dims2x2 = stackalloc long[] { 2, 2 };
            ReadOnlySpan<float> aData = stackalloc float[] { 1f, 2f, 3f, 4f };
            ReadOnlySpan<float> bData = stackalloc float[] { 5f, 6f, 7f, 8f };

            using Tensor a = Tensor.FromF32Finite(aData, dims2x2).Unwrap();
            using Tensor b = Tensor.FromF32Finite(bData, dims2x2).Unwrap();
            using Tensor mm = a.MatMul(b).Unwrap();

            // Zero-GC Span copy
            Span<float> outBuf = stackalloc float[4];
            mm.CopyF32To(outBuf).Unwrap();
            Assert.Equal(19f, outBuf[0], 3);
            Assert.Equal(22f, outBuf[1], 3);
            Assert.Equal(43f, outBuf[2], 3);
            Assert.Equal(50f, outBuf[3], 3);

            // F64 & I64 tensors
            ReadOnlySpan<long> vec2 = stackalloc long[] { 2 };
            ReadOnlySpan<double> dVals = stackalloc double[] { 1.5, -2.5 };
            using Tensor tF64 = Tensor.FromF64(dVals, vec2).Unwrap();
            Assert.Equal(20u, tF64.DTypeTag().Unwrap());
            Assert.Equal(-2.5, tF64.ToF64Array().Unwrap()[1], 6);

            ReadOnlySpan<long> iVals = stackalloc long[] { 11L, -22L };
            using Tensor tI64 = Tensor.FromI64(iVals, vec2).Unwrap();
            Assert.Equal(9u, tI64.DTypeTag().Unwrap());
            Assert.Equal(-22L, tI64.ToI64Array().Unwrap()[1]);

            // Compile-time phantom typestate: Finite + MaskSafe -> MaskSafe -> softmax -> Finite
            ReadOnlySpan<float> scores = stackalloc float[] { 1f, 2f, 0.5f, 1.5f };
            using TypedTensor<FiniteState> tFin = TypedTensorOps.FromF32Finite(scores, dims2x2).Unwrap();
            using TypedTensor<MaskSafeState> tMask = TypedTensorOps.CausalMaskF32(2).Unwrap();
            using TypedTensor<MaskSafeState> tMasked = tFin.ApplyAdditiveMask(tMask).Unwrap();
            using TypedTensor<FiniteState> tProbs = tMasked.SoftmaxMaskSafe().Unwrap();
            using TypedTensor<MaskSafeState> tLogProbs = tMasked.LogSoftmaxMaskSafe().Unwrap();

            Span<float> probsBuf = stackalloc float[4];
            tProbs.AsTensor.CopyF32To(probsBuf).Unwrap();
            Assert.InRange(Math.Abs(probsBuf[0] - 1.0f), 0f, 1e-4f);
            Assert.InRange(Math.Abs(probsBuf[1]), 0f, 1e-4f);
            Assert.True(tLogProbs.IsValid);
        }

        [Fact]
        public void VerifiedGradsAndStage0RlSmoke()
        {
            ReadOnlySpan<long> vec2 = stackalloc long[] { 2 };
            ReadOnlySpan<float> gData = stackalloc float[] { 3f, 4f };
            using Tensor g = Tensor.FromF32Finite(gData, vec2).Unwrap();
            PositiveF32 maxNorm = PositiveF32.TryNew(2.5f).Unwrap();

            float totalNorm = Tensor.ClipAndVerifyGrads(new[] { g }, maxNorm).Unwrap();
            Assert.InRange(Math.Abs(totalNorm - 2.5f), 0f, 1e-3f);

            ReadOnlySpan<float> pol = stackalloc float[] { -1.0f, -0.8f };
            ReadOnlySpan<float> old = stackalloc float[] { -1.1f, -0.9f };
            ReadOnlySpan<float> adv = stackalloc float[] { 1.0f, -0.5f };
            ReadOnlySpan<float> refp = stackalloc float[] { -1.05f, -0.85f };
            GrpoLossResult grpo = SynopRuntime.GrpoLoss(pol, old, adv, refp).Unwrap();
            Assert.True(double.IsFinite(grpo.TotalLoss));

            double opd = SynopRuntime.OpdDivergenceLoss(pol, refp, OpdMode.JensenShannon).Unwrap();
            Assert.True(double.IsFinite(opd) && opd >= 0.0);
        }
    }
}
