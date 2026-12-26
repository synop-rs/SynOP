package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.lang.foreign.Arena;
import java.lang.foreign.MemoryLayout.PathElement;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import org.junit.jupiter.api.Test;
import rs.synop.compute.Compute;
import rs.synop.compute.ComputeOps.EvtActivationKind;
import rs.synop.compute.ComputeOps.SubCubicPrecisionMode;
import rs.synop.compute.ComputeOps.SubCubicRecursionMode;
import rs.synop.compute.SubCubicConfig;
import rs.synop.compute.SubCubicPlanResult;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCompute;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopStatus;
import rs.synop.serve.Serve;

final class CutlassEvtSubCubicTest {

    private static float[] pseudoVec(int len, long seed, float scale) {
        long s = seed * 6364136223846793005L + 1L;
        float[] out = new float[len];
        for (int i = 0; i < len; i++) {
            s = s * 6364136223846793005L + 1442695040888963407L;
            float u = (float) (s >>> 33) / (float) (1L << 31);
            out[i] = (u - 0.5f) * 2.0f * scale;
        }
        return out;
    }

    private static float silu(float x) {
        return (float) (x / (1.0 + Math.exp(-x)));
    }

    @Test
    void subCubicPodLayoutsMatchC99StaticAssertsAndExactFieldOffsets() {
        assertEquals(40L, NativeCompute.SUBCUBIC_CONFIG_LAYOUT.byteSize());
        assertEquals(8L, NativeCompute.SUBCUBIC_CONFIG_LAYOUT.byteAlignment());
        assertEquals(0L, NativeCompute.SUBCUBIC_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("recursion_mode")));
        assertEquals(4L, NativeCompute.SUBCUBIC_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("precision_mode")));
        assertEquals(8L, NativeCompute.SUBCUBIC_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("cubic_cutoff_min_dim")));
        assertEquals(16L, NativeCompute.SUBCUBIC_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("sw2_min_dim")));
        assertEquals(24L, NativeCompute.SUBCUBIC_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("seed")));
        assertEquals(32L, NativeCompute.SUBCUBIC_CONFIG_LAYOUT.byteOffset(PathElement.groupElement("enable_permutation")));

        assertEquals(32L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteSize());
        assertEquals(8L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteAlignment());
        assertEquals(0L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteOffset(PathElement.groupElement("theoretical_flop_ratio")));
        assertEquals(8L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteOffset(PathElement.groupElement("recursion_mode")));
        assertEquals(12L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteOffset(PathElement.groupElement("sub_gemm_count")));
        assertEquals(16L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteOffset(PathElement.groupElement("k1_kernel_count")));
        assertEquals(20L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteOffset(PathElement.groupElement("k4_kernel_count")));
        assertEquals(24L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteOffset(PathElement.groupElement("precision_mode")));
        assertEquals(28L, NativeCompute.SUBCUBIC_PLAN_RESULT_LAYOUT.byteOffset(PathElement.groupElement("preserves_bf16_output")));
    }

    @Test
    void cuteSwizzleOffsetInvolutionAndValidationLive() {
        int[][] configs = {{3, 3, 3}, {3, 4, 3}, {3, 2, 3}, {0, 0, 0}};
        int changedFor333 = 0;
        for (int[] cfg : configs) {
            int b = cfg[0], m = cfg[1], s = cfg[2];
            for (long off = 0L; off < 256L; off++) {
                long once = Compute.cuteSwizzleOffset(b, m, s, off).unwrap();
                long twice = Compute.cuteSwizzleOffset(b, m, s, once).unwrap();
                assertEquals(off, twice);
                if (b == 3 && m == 3 && s == 3 && once != off) {
                    changedFor333++;
                }
                if (b == 0) {
                    assertEquals(off, once);
                }
            }
        }
        assertTrue(changedFor333 > 0, "Swizzle<3,3,3> must permute offsets non-trivially");

        assertEquals(
                SynopStatus.ERR_INVALID_ARG,
                Compute.cuteSwizzleOffset(3, 3, 2, 42L).error().status());
    }

    @Test
    void evtMatmulLiveNumericalParityAndGuards() {
        int m = 17, k = 13, n = 16;
        float[] av = pseudoVec(m * k, 11L, 0.5f);
        float[] bv = pseudoVec(k * n, 12L, 0.5f);
        float[] biasV = pseudoVec(n, 13L, 0.25f);
        float[] resV = pseudoVec(m * n, 14L, 0.5f);

        float[] btV = new float[n * k];
        for (int r = 0; r < k; r++) {
            for (int c = 0; c < n; c++) {
                btV[c * k + r] = bv[r * n + c];
            }
        }

        try (Tensor a = Tensor.fromF32Finite(av, new long[] {m, k}).unwrap();
             Tensor b = Tensor.fromF32Finite(bv, new long[] {k, n}).unwrap();
             Tensor bt = Tensor.fromF32Finite(btV, new long[] {n, k}).unwrap();
             Tensor bias = Tensor.fromF32Finite(biasV, new long[] {n}).unwrap();
             Tensor residual = Tensor.fromF32Finite(resV, new long[] {m, n}).unwrap();
             Tensor mmT = a.matmul(b, false).unwrap()) {
            float[] mm = mmT.toF32Array().unwrap();

            // 1. alpha * (A @ B) + beta * residual + bias -> SiLU
            try (Tensor evt = Compute.evtMatmul(
                    a, b, false, bias, residual, 0.75f, 1.25f, EvtActivationKind.SILU, false).unwrap()) {
                float[] got = evt.toF32Array().unwrap();
                assertEquals(m * n, got.length);
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < n; j++) {
                        int idx = i * n + j;
                        float want = silu(0.75f * mm[idx] + 1.25f * resV[idx] + biasV[j]);
                        assertEquals(want, got[idx], 1e-5f);
                    }
                }
            }

            // 2. transposeB=true + ReLU + roundBf16=true
            try (Tensor evtTr = Compute.evtMatmul(
                    a, bt, true, null, null, 1.0f, 0.0f, EvtActivationKind.RELU, true).unwrap()) {
                float[] got = evtTr.toF32Array().unwrap();
                for (int idx = 0; idx < m * n; idx++) {
                    float wantRelu = Math.max(0.0f, mm[idx]);
                    int bits = Float.floatToRawIntBits(got[idx]);
                    assertEquals(0, bits & 0xFFFF);
                    assertEquals(wantRelu, got[idx], 0.02f);
                }
            }

            // 3. SwiGluInterleaved halves N (16 -> 8): silu(gate) * up
            try (Tensor evtSw = Compute.evtMatmul(
                    a, b, false, null, null, 1.0f, 0.0f, EvtActivationKind.SWIGLU_INTERLEAVED, false).unwrap()) {
                assertArrayEquals(new long[] {m, n / 2}, evtSw.shape().unwrap());
                float[] got = evtSw.toF32Array().unwrap();
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < n / 2; j++) {
                        float up = mm[i * n + 2 * j];
                        float gate = mm[i * n + 2 * j + 1];
                        assertEquals(silu(gate) * up, got[i * (n / 2) + j], 1e-5f);
                    }
                }
            }

            // 4. Guards
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Compute.evtMatmul(null, b, false, null, null, 1.0f, 0.0f, EvtActivationKind.NONE, false)
                            .error().status());
            assertEquals(
                    SynopStatus.ERR_NON_FINITE,
                    Compute.evtMatmul(a, b, false, null, null, Float.NaN, 0.0f, EvtActivationKind.NONE, false)
                            .error().status());
            assertEquals(
                    SynopStatus.ERR_NON_FINITE,
                    Compute.evtMatmul(a, b, false, null, null, 1.0f, Float.POSITIVE_INFINITY, EvtActivationKind.NONE, false)
                            .error().status());
            assertEquals(
                    SynopStatus.ERR_INVALID_ARG,
                    Compute.evtMatmul(a, b, false, null, null, 1.0f, 0.0f, 99, false)
                            .error().status());
        }
    }

    @Test
    void subCubicSelectPlanLiveThresholdsAndValidation() {
        SubCubicPlanResult pCubic = Compute.subCubicSelectPlan(128L, 512L, 512L).unwrap();
        assertEquals(SubCubicRecursionMode.CUBIC, pCubic.recursionMode());
        assertEquals(1, pCubic.subGemmCount());
        assertEquals(0, pCubic.k1KernelCount());
        assertEquals(0, pCubic.k4KernelCount());
        assertEquals(1.0, pCubic.theoreticalFlopRatio(), 1e-12);
        assertEquals(SubCubicPrecisionMode.FP32, pCubic.precisionMode());
        assertFalse(pCubic.preservesBf16Output());

        SubCubicPlanResult pSw1 = Compute.subCubicSelectPlan(512L, 1024L, 512L).unwrap();
        assertEquals(SubCubicRecursionMode.SW_LEVEL_1, pSw1.recursionMode());
        assertEquals(7, pSw1.subGemmCount());
        assertEquals(1, pSw1.k1KernelCount());
        assertEquals(6, pSw1.k4KernelCount());
        assertEquals(0.875, pSw1.theoreticalFlopRatio(), 1e-12);

        SubCubicConfig fp8Cfg = new SubCubicConfig(
                SubCubicRecursionMode.AUTO,
                SubCubicPrecisionMode.FP8_E4M3_BF16_OUT,
                256L,
                2048L,
                42L,
                true);
        SubCubicPlanResult pSw2 = Compute.subCubicSelectPlan(2048L, 2048L, 2048L, fp8Cfg).unwrap();
        assertEquals(SubCubicRecursionMode.SW_LEVEL_2, pSw2.recursionMode());
        assertEquals(49, pSw2.subGemmCount());
        assertEquals(8, pSw2.k1KernelCount());
        assertEquals(48, pSw2.k4KernelCount());
        assertEquals(0.765625, pSw2.theoreticalFlopRatio(), 1e-12);
        assertEquals(SubCubicPrecisionMode.FP8_E4M3_BF16_OUT, pSw2.precisionMode());
        assertTrue(pSw2.preservesBf16Output());

        SubCubicConfig fp4Cfg = new SubCubicConfig(
                SubCubicRecursionMode.SW_LEVEL_1,
                SubCubicPrecisionMode.FP4_E2M1_BF16_OUT,
                64L,
                2048L,
                7L,
                true);
        SubCubicPlanResult pFp4 = Compute.subCubicSelectPlan(256L, 256L, 256L, fp4Cfg).unwrap();
        assertEquals(SubCubicPrecisionMode.FP4_E2M1_BF16_OUT, pFp4.precisionMode());
        assertTrue(pFp4.preservesBf16Output());

        assertEquals(
                SynopStatus.ERR_INVALID_ARG,
                Compute.subCubicSelectPlan(0L, 64L, 64L).error().status());
        assertEquals(
                SynopStatus.ERR_INVALID_ARG,
                Compute.subCubicSelectPlan(
                        64L, 64L, 64L,
                        new SubCubicConfig(7, NativeCompute.SYNOP_SUBCUBIC_PRECISION_FP32, 256L, 2048L, 42L, false))
                        .error().status());
        assertEquals(
                SynopStatus.ERR_INVALID_ARG,
                Compute.subCubicSelectPlan(
                        64L, 64L, 64L,
                        new SubCubicConfig(NativeCompute.SYNOP_SUBCUBIC_RECURSION_AUTO, 9, 256L, 2048L, 42L, false))
                        .error().status());
    }

    @Test
    void subCubicMatmulAndSwiGluFusedLiveNumericalParity() {
        int m = 17, k = 13, n = 16, dFf = 11;
        float[] av = pseudoVec(m * k, 11L, 0.5f);
        float[] bv = pseudoVec(k * n, 12L, 0.5f);
        float[] wUpV = pseudoVec(k * dFf, 21L, 0.5f);
        float[] wGateV = pseudoVec(k * dFf, 22L, 0.5f);

        try (Tensor a = Tensor.fromF32Finite(av, new long[] {m, k}).unwrap();
             Tensor b = Tensor.fromF32Finite(bv, new long[] {k, n}).unwrap();
             Tensor wUp = Tensor.fromF32Finite(wUpV, new long[] {k, dFf}).unwrap();
             Tensor wGate = Tensor.fromF32Finite(wGateV, new long[] {k, dFf}).unwrap();
             Tensor mmRefT = a.matmul(b, false).unwrap();
             Tensor refUpT = a.matmul(wUp, false).unwrap();
             Tensor refGateT = a.matmul(wGate, false).unwrap()) {
            float[] mmRef = mmRefT.toF32Array().unwrap();
            float[] refUp = refUpT.toF32Array().unwrap();
            float[] refGate = refGateT.toF32Array().unwrap();

            // 1. Default config (null)
            try (Tensor scDef = Compute.subCubicMatmul(a, b).unwrap()) {
                assertArrayEquals(mmRef, scDef.toF32Array().unwrap(), 1e-4f);
            }

            // 2. SW-Level 1 FP32 with quadrant permutation on odd dims
            SubCubicConfig sw1Cfg = new SubCubicConfig(
                    SubCubicRecursionMode.SW_LEVEL_1,
                    SubCubicPrecisionMode.FP32,
                    2L,
                    2048L,
                    123L,
                    true);
            try (Tensor sc1 = Compute.subCubicMatmul(a, b, sw1Cfg).unwrap()) {
                assertArrayEquals(mmRef, sc1.toF32Array().unwrap(), 1e-4f);
            }

            // 3. SW-Level 2 FP32
            SubCubicConfig sw2Cfg = new SubCubicConfig(
                    SubCubicRecursionMode.SW_LEVEL_2,
                    SubCubicPrecisionMode.FP32,
                    2L,
                    4L,
                    456L,
                    true);
            try (Tensor sc2 = Compute.subCubicMatmul(a, b, sw2Cfg).unwrap()) {
                assertArrayEquals(mmRef, sc2.toF32Array().unwrap(), 1e-3f);
            }

            // 4. Fused SubCubic SwiGLU
            try (Tensor fused = Compute.subCubicMatmulSwiGluFused(a, wUp, wGate, sw1Cfg).unwrap()) {
                assertArrayEquals(new long[] {m, dFf}, fused.shape().unwrap());
                float[] got = fused.toF32Array().unwrap();
                for (int idx = 0; idx < m * dFf; idx++) {
                    assertEquals(silu(refGate[idx]) * refUp[idx], got[idx], 1e-4f);
                }
            }

            // 5. Null guards
            assertEquals(SynopStatus.ERR_NULL_POINTER, Compute.subCubicMatmul(null, b).error().status());
            assertEquals(SynopStatus.ERR_NULL_POINTER, Compute.subCubicMatmul(a, null).error().status());
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Compute.subCubicMatmulSwiGluFused(null, wUp, wGate).error().status());
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Compute.subCubicMatmulSwiGluFused(a, null, wGate).error().status());
            assertEquals(
                    SynopStatus.ERR_NULL_POINTER,
                    Compute.subCubicMatmulSwiGluFused(a, wUp, null).error().status());
        }
    }

    @Test
    void subCubicDyadicEvictionOrderLivePermutationAndGuards() throws Throwable {
        assertArrayEquals(new long[0], Serve.subCubicDyadicEvictionOrder(0L).unwrap());
        assertArrayEquals(new long[] {0L}, Serve.subCubicDyadicEvictionOrder(1L).unwrap());

        long[] order8 = Serve.subCubicDyadicEvictionOrder(8L).unwrap();
        assertEquals(8, order8.length);
        assertEquals(4L, order8[0]);
        long[] sorted8 = order8.clone();
        Arrays.sort(sorted8);
        assertArrayEquals(new long[] {0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L}, sorted8);

        long[] order5 = Serve.subCubicDyadicEvictionOrder(5L).unwrap();
        assertEquals(5, order5.length);
        long[] sorted5 = order5.clone();
        Arrays.sort(sorted5);
        assertArrayEquals(new long[] {0L, 1L, 2L, 3L, 4L}, sorted5);

        assertEquals(
                SynopStatus.ERR_INVALID_ARG,
                Serve.subCubicDyadicEvictionOrder(-1L).error().status());

        // Direct FFM guard verification: undersized cap & null out_order/out_len
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment buf4 = arena.allocate(ValueLayout.JAVA_LONG, 4L);
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);

            int stNullLen = (int) NativeServe.SYNOP_SUBCUBIC_DYADIC_EVICTION_ORDER.invokeExact(
                    8L, buf4, 4L, MemorySegment.NULL);
            assertEquals(SynopStatus.ERR_NULL_POINTER.code(), stNullLen);

            int stNullBuf = (int) NativeServe.SYNOP_SUBCUBIC_DYADIC_EVICTION_ORDER.invokeExact(
                    8L, MemorySegment.NULL, 0L, outLen);
            assertEquals(SynopStatus.ERR_NULL_POINTER.code(), stNullBuf);
            assertEquals(8L, outLen.get(ValueLayout.JAVA_LONG, 0L));

            int stTooSmall = (int) NativeServe.SYNOP_SUBCUBIC_DYADIC_EVICTION_ORDER.invokeExact(
                    8L, buf4, 4L, outLen);
            assertEquals(SynopStatus.ERR_INVALID_ARG.code(), stTooSmall);
            assertEquals(8L, outLen.get(ValueLayout.JAVA_LONG, 0L));
        }
    }
}
