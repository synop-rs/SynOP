using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SynOP.Compute;
using SynOP.Core;
using SynOP.Native;
using SynOP.Safety;
using SynOP.Serve;
using Xunit;

namespace SynOP.Tests
{
    public sealed class CutlassEvtSubCubicTests
    {
        private static float[] PseudoVec(int len, ulong seed, float scale = 0.5f)
        {
            ulong s = unchecked(seed * 6364136223846793005UL + 1UL);
            float[] outArr = new float[len];
            for (int i = 0; i < len; i++)
            {
                s = unchecked(s * 6364136223846793005UL + 1442695040888963407UL);
                float u = (float)(s >> 33) / (float)(1UL << 31);
                outArr[i] = (u - 0.5f) * 2.0f * scale;
            }
            return outArr;
        }

        private static float Silu(float x)
        {
            return x / (1.0f + MathF.Exp(-x));
        }

        [Fact]
        public void SubCubicPodStructSizesAndFieldOffsetsMatchC99StaticAsserts()
        {
            Assert.Equal(40, Unsafe.SizeOf<SynopSubCubicConfig>());
            Assert.Equal(32, Unsafe.SizeOf<SynopSubCubicPlanResult>());

            // Verify every field offset byte-for-byte against synop_c_compute.h
            Assert.Equal((IntPtr)0, Marshal.OffsetOf<SynopSubCubicConfig>(nameof(SynopSubCubicConfig.RecursionMode)));
            Assert.Equal((IntPtr)4, Marshal.OffsetOf<SynopSubCubicConfig>(nameof(SynopSubCubicConfig.PrecisionMode)));
            Assert.Equal((IntPtr)8, Marshal.OffsetOf<SynopSubCubicConfig>(nameof(SynopSubCubicConfig.CubicCutoffMinDim)));
            Assert.Equal((IntPtr)16, Marshal.OffsetOf<SynopSubCubicConfig>(nameof(SynopSubCubicConfig.Sw2MinDim)));
            Assert.Equal((IntPtr)24, Marshal.OffsetOf<SynopSubCubicConfig>(nameof(SynopSubCubicConfig.Seed)));
            Assert.Equal((IntPtr)32, Marshal.OffsetOf<SynopSubCubicConfig>(nameof(SynopSubCubicConfig.EnablePermutation)));

            Assert.Equal((IntPtr)0, Marshal.OffsetOf<SynopSubCubicPlanResult>(nameof(SynopSubCubicPlanResult.TheoreticalFlopRatio)));
            Assert.Equal((IntPtr)8, Marshal.OffsetOf<SynopSubCubicPlanResult>(nameof(SynopSubCubicPlanResult.RecursionMode)));
            Assert.Equal((IntPtr)12, Marshal.OffsetOf<SynopSubCubicPlanResult>(nameof(SynopSubCubicPlanResult.SubGemmCount)));
            Assert.Equal((IntPtr)16, Marshal.OffsetOf<SynopSubCubicPlanResult>(nameof(SynopSubCubicPlanResult.K1KernelCount)));
            Assert.Equal((IntPtr)20, Marshal.OffsetOf<SynopSubCubicPlanResult>(nameof(SynopSubCubicPlanResult.K4KernelCount)));
            Assert.Equal((IntPtr)24, Marshal.OffsetOf<SynopSubCubicPlanResult>(nameof(SynopSubCubicPlanResult.PrecisionMode)));
            Assert.Equal((IntPtr)28, Marshal.OffsetOf<SynopSubCubicPlanResult>(nameof(SynopSubCubicPlanResult.PreservesBf16Output)));
        }

        [Fact]
        public void CuteSwizzleOffsetInvolutionAndValidationLive()
        {
            (uint b, uint m, uint s)[] configs = new[]
            {
                (3u, 3u, 3u),
                (3u, 4u, 3u),
                (3u, 2u, 3u),
                (0u, 0u, 0u),
            };

            int changedFor333 = 0;
            foreach ((uint b, uint m, uint s) in configs)
            {
                for (nuint off = 0; off < 256; off++)
                {
                    nuint once = SynopCompute.CuteSwizzleOffset(b, m, s, off).Unwrap();
                    nuint twice = SynopCompute.CuteSwizzleOffset(b, m, s, once).Unwrap();
                    Assert.Equal(off, twice);
                    if (b == 3u && m == 3u && s == 3u && once != off)
                    {
                        changedFor333++;
                    }
                    if (b == 0u)
                    {
                        Assert.Equal(off, once);
                    }
                }
            }
            Assert.True(changedFor333 > 0, "Swizzle<3,3,3> must permute offsets non-trivially");

            // Invalid shift < b_bits must return ErrInvalidArg
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SynopCompute.CuteSwizzleOffset(3u, 3u, 2u, 42).Error.Code);
        }

        [Fact]
        public void EvtMatmulLiveNumericalParityAndGuards()
        {
            const int m = 17, k = 13, n = 16;
            float[] av = PseudoVec(m * k, 11UL, 0.5f);
            float[] bv = PseudoVec(k * n, 12UL, 0.5f);
            float[] biasV = PseudoVec(n, 13UL, 0.25f);
            float[] resV = PseudoVec(m * n, 14UL, 0.5f);

            // Build B^T [n, k] for transposeB=true check
            float[] btV = new float[n * k];
            for (int r = 0; r < k; r++)
            {
                for (int c = 0; c < n; c++)
                {
                    btV[c * k + r] = bv[r * n + c];
                }
            }

            using Tensor a = Tensor.FromF32Finite(av, new long[] { m, k }).Unwrap();
            using Tensor b = Tensor.FromF32Finite(bv, new long[] { k, n }).Unwrap();
            using Tensor bt = Tensor.FromF32Finite(btV, new long[] { n, k }).Unwrap();
            using Tensor bias = Tensor.FromF32Finite(biasV, new long[] { n }).Unwrap();
            using Tensor residual = Tensor.FromF32Finite(resV, new long[] { m, n }).Unwrap();
            using Tensor mmT = a.MatMul(b, transposeB: false).Unwrap();
            float[] mm = mmT.ToF32Array().Unwrap();

            // 1. alpha * (A @ B) + beta * residual + bias -> SiLU
            using (Tensor evt = SynopCompute.EvtMatmul(
                a, b,
                transposeB: false,
                bias: bias,
                residual: residual,
                alpha: 0.75f,
                beta: 1.25f,
                activation: EvtActivationKind.Silu,
                roundBf16: false).Unwrap())
            {
                float[] got = evt.ToF32Array().Unwrap();
                Assert.Equal(m * n, got.Length);
                for (int i = 0; i < m; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        int idx = i * n + j;
                        float want = Silu(0.75f * mm[idx] + 1.25f * resV[idx] + biasV[j]);
                        Assert.InRange(MathF.Abs(got[idx] - want), 0.0f, 1e-5f);
                    }
                }
            }

            // 2. transposeB=true + ReLU + roundBf16=true
            using (Tensor evtTr = SynopCompute.EvtMatmul(
                a, bt,
                transposeB: true,
                bias: null,
                residual: null,
                alpha: 1.0f,
                beta: 0.0f,
                activation: EvtActivationKind.Relu,
                roundBf16: true).Unwrap())
            {
                float[] got = evtTr.ToF32Array().Unwrap();
                for (int idx = 0; idx < m * n; idx++)
                {
                    float wantRelu = MathF.Max(0.0f, mm[idx]);
                    int bits = BitConverter.SingleToInt32Bits(got[idx]);
                    Assert.Equal(0, bits & 0xFFFF);
                    Assert.InRange(MathF.Abs(got[idx] - wantRelu), 0.0f, 0.02f);
                }
            }

            // 3. SwiGluInterleaved halves N (16 -> 8): silu(gate) * up
            using (Tensor evtSw = SynopCompute.EvtMatmul(
                a, b,
                transposeB: false,
                bias: null,
                residual: null,
                alpha: 1.0f,
                beta: 0.0f,
                activation: EvtActivationKind.SwiGluInterleaved,
                roundBf16: false).Unwrap())
            {
                long[] shape = evtSw.Shape().Unwrap();
                Assert.Equal(new long[] { m, n / 2 }, shape);
                float[] got = evtSw.ToF32Array().Unwrap();
                for (int i = 0; i < m; i++)
                {
                    for (int j = 0; j < n / 2; j++)
                    {
                        float up = mm[i * n + 2 * j];
                        float gate = mm[i * n + 2 * j + 1];
                        float want = Silu(gate) * up;
                        Assert.InRange(MathF.Abs(got[i * (n / 2) + j] - want), 0.0f, 1e-5f);
                    }
                }
            }

            // 4. Guards: null tensor, non-finite alpha/beta, invalid activation kind
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopCompute.EvtMatmul(null!, b).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNonFinite,
                SynopCompute.EvtMatmul(a, b, alpha: float.NaN).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNonFinite,
                SynopCompute.EvtMatmul(a, b, beta: float.PositiveInfinity).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SynopCompute.EvtMatmul(a, b, activation: (EvtActivationKind)99u).Error.Code);
        }

        [Fact]
        public void SubCubicSelectPlanLiveThresholdsAndValidation()
        {
            // Small dim -> Cubic
            SubCubicPlanResult pCubic = SynopCompute.SubCubicSelectPlan(128, 512, 512).Unwrap();
            Assert.Equal(SubCubicRecursionMode.Cubic, pCubic.RecursionMode);
            Assert.Equal(1u, pCubic.SubGemmCount);
            Assert.Equal(0u, pCubic.K1KernelCount);
            Assert.Equal(0u, pCubic.K4KernelCount);
            Assert.InRange(Math.Abs(pCubic.TheoreticalFlopRatio - 1.0), 0.0, 1e-12);
            Assert.Equal(SubCubicPrecisionMode.Fp32, pCubic.PrecisionMode);
            Assert.False(pCubic.PreservesBf16Output);

            // Medium dim -> SW-Level 1
            SubCubicPlanResult pSw1 = SynopCompute.SubCubicSelectPlan(512, 1024, 512).Unwrap();
            Assert.Equal(SubCubicRecursionMode.SwLevel1, pSw1.RecursionMode);
            Assert.Equal(7u, pSw1.SubGemmCount);
            Assert.Equal(1u, pSw1.K1KernelCount);
            Assert.Equal(6u, pSw1.K4KernelCount);
            Assert.InRange(Math.Abs(pSw1.TheoreticalFlopRatio - 0.875), 0.0, 1e-12);

            // Large dim + FP8 config -> SW-Level 2 preserving BF16 output
            SubCubicConfig fp8Cfg = new SubCubicConfig(
                recursionMode: SubCubicRecursionMode.Auto,
                precisionMode: SubCubicPrecisionMode.Fp8E4m3Bf16Out,
                cubicCutoffMinDim: 256UL,
                sw2MinDim: 2048UL,
                seed: 42UL,
                enablePermutation: true);
            SubCubicPlanResult pSw2 = SynopCompute.SubCubicSelectPlan(2048, 2048, 2048, fp8Cfg).Unwrap();
            Assert.Equal(SubCubicRecursionMode.SwLevel2, pSw2.RecursionMode);
            Assert.Equal(49u, pSw2.SubGemmCount);
            Assert.Equal(8u, pSw2.K1KernelCount);
            Assert.Equal(48u, pSw2.K4KernelCount);
            Assert.InRange(Math.Abs(pSw2.TheoreticalFlopRatio - 0.765625), 0.0, 1e-12);
            Assert.Equal(SubCubicPrecisionMode.Fp8E4m3Bf16Out, pSw2.PrecisionMode);
            Assert.True(pSw2.PreservesBf16Output);

            // FP4 config also preserves BF16 output
            SubCubicConfig fp4Cfg = new SubCubicConfig(
                recursionMode: SubCubicRecursionMode.SwLevel1,
                precisionMode: SubCubicPrecisionMode.Fp4E2m1Bf16Out,
                cubicCutoffMinDim: 64UL,
                sw2MinDim: 2048UL,
                seed: 7UL,
                enablePermutation: true);
            SubCubicPlanResult pFp4 = SynopCompute.SubCubicSelectPlan(256, 256, 256, fp4Cfg).Unwrap();
            Assert.Equal(SubCubicPrecisionMode.Fp4E2m1Bf16Out, pFp4.PrecisionMode);
            Assert.True(pFp4.PreservesBf16Output);

            // Validation guards
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SynopCompute.SubCubicSelectPlan(0, 64, 64).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SynopCompute.SubCubicSelectPlan(
                    64, 64, 64,
                    new SubCubicConfig(recursionMode: (SubCubicRecursionMode)7)).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SynopCompute.SubCubicSelectPlan(
                    64, 64, 64,
                    new SubCubicConfig(precisionMode: (SubCubicPrecisionMode)9u)).Error.Code);
        }

        [Fact]
        public void SubCubicMatmulAndSwiGluFusedLiveNumericalParity()
        {
            const int m = 17, k = 13, n = 16, dFf = 11;
            float[] av = PseudoVec(m * k, 11UL, 0.5f);
            float[] bv = PseudoVec(k * n, 12UL, 0.5f);
            float[] wUpV = PseudoVec(k * dFf, 21UL, 0.5f);
            float[] wGateV = PseudoVec(k * dFf, 22UL, 0.5f);

            using Tensor a = Tensor.FromF32Finite(av, new long[] { m, k }).Unwrap();
            using Tensor b = Tensor.FromF32Finite(bv, new long[] { k, n }).Unwrap();
            using Tensor wUp = Tensor.FromF32Finite(wUpV, new long[] { k, dFf }).Unwrap();
            using Tensor wGate = Tensor.FromF32Finite(wGateV, new long[] { k, dFf }).Unwrap();
            using Tensor mmRefT = a.MatMul(b, transposeB: false).Unwrap();
            float[] mmRef = mmRefT.ToF32Array().Unwrap();

            // 1. Default config (null)
            using (Tensor scDef = SynopCompute.SubCubicMatmul(a, b).Unwrap())
            {
                float[] got = scDef.ToF32Array().Unwrap();
                for (int i = 0; i < mmRef.Length; i++)
                {
                    Assert.InRange(MathF.Abs(got[i] - mmRef[i]), 0.0f, 1e-4f);
                }
            }

            // 2. SW-Level 1 FP32 with quadrant permutation on odd dims
            SubCubicConfig sw1Cfg = new SubCubicConfig(
                recursionMode: SubCubicRecursionMode.SwLevel1,
                precisionMode: SubCubicPrecisionMode.Fp32,
                cubicCutoffMinDim: 2UL,
                sw2MinDim: 2048UL,
                seed: 123UL,
                enablePermutation: true);
            using (Tensor sc1 = SynopCompute.SubCubicMatmul(a, b, sw1Cfg).Unwrap())
            {
                float[] got = sc1.ToF32Array().Unwrap();
                for (int i = 0; i < mmRef.Length; i++)
                {
                    Assert.InRange(MathF.Abs(got[i] - mmRef[i]), 0.0f, 1e-4f);
                }
            }

            // 3. SW-Level 2 FP32
            SubCubicConfig sw2Cfg = new SubCubicConfig(
                recursionMode: SubCubicRecursionMode.SwLevel2,
                precisionMode: SubCubicPrecisionMode.Fp32,
                cubicCutoffMinDim: 2UL,
                sw2MinDim: 4UL,
                seed: 456UL,
                enablePermutation: true);
            using (Tensor sc2 = SynopCompute.SubCubicMatmul(a, b, sw2Cfg).Unwrap())
            {
                float[] got = sc2.ToF32Array().Unwrap();
                for (int i = 0; i < mmRef.Length; i++)
                {
                    Assert.InRange(MathF.Abs(got[i] - mmRef[i]), 0.0f, 1e-3f);
                }
            }

            // 4. Fused SubCubic SwiGLU matches silu(x @ wGate) * (x @ wUp)
            using Tensor refUpT = a.MatMul(wUp, transposeB: false).Unwrap();
            using Tensor refGateT = a.MatMul(wGate, transposeB: false).Unwrap();
            float[] refUp = refUpT.ToF32Array().Unwrap();
            float[] refGate = refGateT.ToF32Array().Unwrap();

            using (Tensor fused = SynopCompute.SubCubicMatmulSwiGluFused(a, wUp, wGate, sw1Cfg).Unwrap())
            {
                Assert.Equal(new long[] { m, dFf }, fused.Shape().Unwrap());
                float[] got = fused.ToF32Array().Unwrap();
                for (int idx = 0; idx < m * dFf; idx++)
                {
                    float want = Silu(refGate[idx]) * refUp[idx];
                    Assert.InRange(MathF.Abs(got[idx] - want), 0.0f, 1e-4f);
                }
            }

            // 5. Null guards
            Assert.Equal(SynopStatus.ErrNullPointer, SynopCompute.SubCubicMatmul(null!, b).Error.Code);
            Assert.Equal(SynopStatus.ErrNullPointer, SynopCompute.SubCubicMatmul(a, null!).Error.Code);
            Assert.Equal(SynopStatus.ErrNullPointer, SynopCompute.SubCubicMatmulSwiGluFused(null!, wUp, wGate).Error.Code);
            Assert.Equal(SynopStatus.ErrNullPointer, SynopCompute.SubCubicMatmulSwiGluFused(a, null!, wGate).Error.Code);
            Assert.Equal(SynopStatus.ErrNullPointer, SynopCompute.SubCubicMatmulSwiGluFused(a, wUp, null!).Error.Code);
        }

        [Fact]
        public void SubCubicDyadicEvictionOrderLivePermutationAndGuards()
        {
            // Empty case: numGroups == 0
            nuint[] empty = ServeRuntime.SubCubicDyadicEvictionOrder(0).Unwrap();
            Assert.Empty(empty);

            // Single group
            Assert.Equal(new nuint[] { 0 }, ServeRuntime.SubCubicDyadicEvictionOrder(1).Unwrap());

            // Dyadic power-of-two case (numGroups == 8): first evicted is midpoint 4, exact permutation of 0..7
            nuint[] order8 = ServeRuntime.SubCubicDyadicEvictionOrder(8).Unwrap();
            Assert.Equal(8, order8.Length);
            Assert.Equal((nuint)4, order8[0]);
            nuint[] sorted8 = (nuint[])order8.Clone();
            Array.Sort(sorted8);
            for (int i = 0; i < 8; i++)
            {
                Assert.Equal((nuint)i, sorted8[i]);
            }

            // Non-power-of-two case (numGroups == 5): exact permutation of 0..4
            nuint[] order5 = ServeRuntime.SubCubicDyadicEvictionOrder(5).Unwrap();
            Assert.Equal(5, order5.Length);
            nuint[] sorted5 = (nuint[])order5.Clone();
            Array.Sort(sorted5);
            for (int i = 0; i < 5; i++)
            {
                Assert.Equal((nuint)i, sorted5[i]);
            }

            // Zero-GC Span overload & undersized / empty buffer error guards
            Span<nuint> span8 = stackalloc nuint[8];
            Assert.Equal((nuint)8, ServeRuntime.SubCubicDyadicEvictionOrderInto(8, span8).Unwrap());
            for (int i = 0; i < 8; i++)
            {
                Assert.Equal(order8[i], span8[i]);
            }

            Span<nuint> tooSmall = stackalloc nuint[4];
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                ServeRuntime.SubCubicDyadicEvictionOrderInto(8, tooSmall).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                ServeRuntime.SubCubicDyadicEvictionOrderInto(8, Span<nuint>.Empty).Error.Code);
        }
    }
}
