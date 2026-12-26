package rs.synop;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import rs.synop.compute.AelifParams;
import rs.synop.compute.Complex64;
import rs.synop.compute.Compute;
import rs.synop.compute.ComputeGenerator;
import rs.synop.compute.ComputeKernelCatalog;
import rs.synop.compute.ComputeOps.ActivationOp;
import rs.synop.compute.ComputeOps.BinaryOp;
import rs.synop.compute.ComputeOps.CmpOp;
import rs.synop.compute.ComputeOps.GgufScheme;
import rs.synop.compute.ComputeOps.InterpolateMode;
import rs.synop.compute.ComputeOps.LossReduction;
import rs.synop.compute.ComputeOps.PadMode;
import rs.synop.compute.ComputeOps.UnaryMathOp;
import rs.synop.compute.ComputeOutputs.AelifStepOutput;
import rs.synop.compute.ComputeOutputs.BatchNorm2dOutput;
import rs.synop.compute.ComputeOutputs.BinaryBwdOutput;
import rs.synop.compute.ComputeOutputs.ConvBwdOutput;
import rs.synop.compute.ComputeOutputs.FlashAttnOutput;
import rs.synop.compute.ComputeOutputs.Fp8QuantizedWeight;
import rs.synop.compute.ComputeOutputs.FusedResidualRmsNormOutput;
import rs.synop.compute.ComputeOutputs.GatedBwdOutput;
import rs.synop.compute.ComputeOutputs.GroupInt4PackedWeight;
import rs.synop.compute.ComputeOutputs.GumbelSample;
import rs.synop.compute.ComputeOutputs.LayerNormOutput;
import rs.synop.compute.ComputeOutputs.LifStepOutput;
import rs.synop.compute.ComputeOutputs.LossGrad;
import rs.synop.compute.ComputeOutputs.LossTwoGrads;
import rs.synop.compute.ComputeOutputs.NormBwdOutput;
import rs.synop.compute.ComputeOutputs.RmsNormBwdOutput;
import rs.synop.compute.ComputeOutputs.RmsNormOutput;
import rs.synop.compute.ComputeOutputs.SdpaBwdOutput;
import rs.synop.compute.ComputeOutputs.SdpaOutput;
import rs.synop.compute.ComputeOutputs.SsmScanBwdOutput;
import rs.synop.compute.ComputeOutputs.SsmScanOutput;
import rs.synop.compute.ComputeOutputs.TripletLossGrads;
import rs.synop.compute.ComputeOutputs.ValueIndexPair;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCompute;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

final class Stage2ComputeTest {

    @Test
    void allFourPodStructLayoutsMatchC99StaticAssertsByteForByte() {
        assertEquals(136L, NativeCompute.FLASH_ATTN_RECEIPT_LAYOUT.byteSize());
        assertEquals(48L, NativeCompute.AELIF_PARAMS_LAYOUT.byteSize());
        assertEquals(16L, NativeCompute.COMPLEX64_LAYOUT.byteSize());
        assertEquals(48L, NativeCompute.COMPUTE_KERNEL_CATALOG_LAYOUT.byteSize());
    }

    @Test
    void integerTensorIngressAndReadbackU32AndI32() {
        int[] u32Vals = {0, 7, 42, 1024};
        int[] i32Vals = {-5, 0, 3, -99};
        try (Tensor tu = Compute.tensorFromU32(u32Vals, new long[] {2, 2}).unwrap();
             Tensor ti = Compute.tensorFromI32(i32Vals, new long[] {4}).unwrap()) {
            assertArrayEquals(new long[] {2, 2}, tu.shape().unwrap());
            assertArrayEquals(u32Vals, Compute.tensorToU32Array(tu).unwrap());
            assertArrayEquals(i32Vals, Compute.tensorToI32Array(ti).unwrap());
        }
    }

    @Test
    void elementwiseBroadcastCmpActivationsUnaryMathAndMaskSafe() {
        try (Tensor a = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {2, 2}).unwrap();
             Tensor b = Tensor.fromF32(new float[] {10f, 20f}, new long[] {1, 2}).unwrap();
             Tensor sum = Compute.binaryBroadcast(a, b, BinaryOp.ADD).unwrap();
             Tensor cmp = Compute.cmpBroadcast(a, b, CmpOp.LT).unwrap();
             Tensor filled = Compute.maskedFill(a, cmp, -1f).unwrap();
             Tensor relu = Compute.activation(
                     Tensor.fromF32(new float[] {-2f, 0f, 3f, 4f}, new long[] {4}).unwrap(),
                     ActivationOp.RELU).unwrap();
             Tensor sq = Compute.unaryMath(a, UnaryMathOp.POW_SCALAR, 2.0f, 0.0f).unwrap();
             Tensor swi = Compute.swiglu(a, a).unwrap();
             Tensor geg = Compute.geglu(a, a).unwrap();
             Tensor pw = Tensor.fromF32(new float[] {0.25f}, new long[] {1}).unwrap();
             Tensor prelu = Compute.prelu(a, pw).unwrap();
             Tensor bias = Tensor.fromF32(new float[] {0.5f, -0.5f}, new long[] {2}).unwrap();
             Tensor biased = Compute.addBias(a, bias, 1L).unwrap();
             Tensor drop = Compute.dropout(a, 0.0f, 42L).unwrap();
             Tensor mask = Tensor.causalMaskF32(2L).unwrap();
             Tensor maskedScores = Compute.applyAdditiveMask(a, mask).unwrap();
             Tensor lsmSafe = Compute.logSoftmaxMaskSafe(maskedScores).unwrap();
             Tensor lsm = Compute.logSoftmax(a).unwrap();
             Tensor bf16 = Compute.castF32ToBf16(a).unwrap();
             Tensor backF32 = Compute.castBf16ToF32(bf16).unwrap()) {
            assertArrayEquals(new float[] {11f, 22f, 13f, 24f}, sum.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {1f, 1f, 1f, 1f}, cmp.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {-1f, -1f, -1f, -1f}, filled.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {0f, 0f, 3f, 4f}, relu.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {1f, 4f, 9f, 16f}, sq.toF32Array().unwrap(), 1e-4f);
            assertEquals(4L, swi.numel().unwrap());
            assertEquals(4L, geg.numel().unwrap());
            assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, prelu.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {1.5f, 1.5f, 3.5f, 3.5f}, biased.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, drop.toF32Array().unwrap(), 1e-5f);
            assertTrue(Float.isInfinite(lsmSafe.toF32Array().unwrap()[1]));
            assertEquals(4L, lsm.numel().unwrap());
            assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, backF32.toF32Array().unwrap(), 1e-2f);
        }

        try (Tensor table = Tensor.fromF32(
                     new float[] {10f, 11f, 20f, 21f, 30f, 31f}, new long[] {3, 2}).unwrap();
             Tensor ids = Compute.tensorFromU32(new int[] {2, 0}, new long[] {2}).unwrap();
             Tensor emb = Compute.embedding(table, ids).unwrap()) {
            assertArrayEquals(new float[] {30f, 31f, 10f, 11f}, emb.toF32Array().unwrap(), 1e-5f);
        }
    }

    @Test
    void normalizationOpsRmsLayerGroupAndBatchNorm2d() {
        try (Tensor x = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {1, 4}).unwrap();
             Tensor w = Tensor.fromF32(new float[] {1f, 1f, 1f, 1f}, new long[] {4}).unwrap();
             Tensor b = Tensor.fromF32(new float[] {0f, 0f, 0f, 0f}, new long[] {4}).unwrap();
             RmsNormOutput rms = Compute.rmsnorm(x, w, 1e-5f).unwrap();
             LayerNormOutput ln = Compute.layernorm(x, w, b, 1e-5f).unwrap()) {
            assertEquals(4L, rms.y().numel().unwrap());
            assertEquals(1L, rms.rstd().numel().unwrap());
            float[] lnOut = ln.y().toF32Array().unwrap();
            float mean = (lnOut[0] + lnOut[1] + lnOut[2] + lnOut[3]) / 4.0f;
            assertEquals(0.0f, mean, 1e-4f);
            assertEquals(2.5f, ln.mean().toF32Array().unwrap()[0], 1e-4f);
        }

        // NCHW [1, 2, 2, 2]
        float[] nchw = {1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f};
        try (Tensor x4d = Tensor.fromF32(nchw, new long[] {1, 2, 2, 2}).unwrap();
             Tensor gamma = Tensor.fromF32(new float[] {1f, 1f}, new long[] {2}).unwrap();
             Tensor beta = Tensor.fromF32(new float[] {0f, 0f}, new long[] {2}).unwrap();
             Tensor rMean = Tensor.fromF32(new float[] {0f, 0f}, new long[] {2}).unwrap();
             Tensor rVar = Tensor.fromF32(new float[] {1f, 1f}, new long[] {2}).unwrap();
             LayerNormOutput gn = Compute.groupnorm(x4d, gamma, beta, 2L, 1e-5f).unwrap();
             BatchNorm2dOutput bn = Compute.batchnorm2d(
                     x4d, gamma, beta, rMean, rVar, true, 0.1f, 1e-5f).unwrap()) {
            assertArrayEquals(new long[] {1, 2, 2, 2}, gn.y().shape().unwrap());
            assertArrayEquals(new long[] {1, 2, 2, 2}, bn.y().shape().unwrap());
            assertEquals(2L, bn.newRunningMean().numel().unwrap());
            assertEquals(2L, bn.newRunningVar().numel().unwrap());
        }
    }

    @Test
    void reductionsAndShapeIndexOps() {
        try (Tensor x = Tensor.fromF32(new float[] {1f, 5f, 3f, 2f, 4f, 6f}, new long[] {2, 3}).unwrap();
             Tensor sum = Compute.sumDim(x, 1L, false).unwrap();
             Tensor mean = Compute.meanDim(x, 1L, false).unwrap();
             Tensor var = Compute.varDim(x, 1L, false, false).unwrap();
             Tensor lse = Compute.logsumexpDim(x, 1L, false).unwrap();
             Tensor argmax = Compute.argmaxDim(x, 1L).unwrap();
             Tensor cumsum = Compute.cumsumDim(x, 1L, false).unwrap();
             ValueIndexPair topk = Compute.topkDim(x, 2L, 1L, true).unwrap();
             ValueIndexPair maxDim = Compute.maxMinDim(x, 1L, true, false).unwrap();
             Tensor cat = Compute.catDim(new Tensor[] {x, x}, 0L).unwrap();
             Tensor stack = Compute.stackDim(new Tensor[] {x, x}, 0L).unwrap();
             Tensor sliced = Compute.sliceDim(x, 1L, 1L, 3L).unwrap();
             Tensor permuted = Compute.permuteNd(x, new long[] {1, 0}).unwrap();
             Tensor idx = Compute.tensorFromU32(new int[] {2, 0}, new long[] {2}).unwrap();
             Tensor selected = Compute.indexSelect(x, 1L, idx).unwrap();
             Tensor gatherIdx = Compute.tensorFromU32(new int[] {1, 2}, new long[] {2, 1}).unwrap();
             Tensor gathered = Compute.gatherDim(x, 1L, gatherIdx).unwrap();
             Tensor scattered = Compute.scatterAddDim(new long[] {2, 3}, 1L, gatherIdx, gathered).unwrap();
             Tensor mask = Tensor.fromF32(new float[] {1f, 0f, 1f, 0f, 1f, 0f}, new long[] {2, 3}).unwrap();
             Tensor zeros = Tensor.zerosF32(new long[] {2, 3}).unwrap();
             Tensor where = Compute.whereSelect(mask, x, zeros).unwrap();
             Tensor sqMat = Tensor.onesF32(new long[] {2, 2}).unwrap();
             Tensor tril = Compute.trilTriu(sqMat, 0, false).unwrap();
             Tensor t4d = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f, 5f, 6f}, new long[] {1, 2, 3, 1}).unwrap();
             Tensor t12 = Compute.transpose12(t4d).unwrap()) {
            assertArrayEquals(new float[] {9f, 12f}, sum.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {3f, 4f}, mean.toF32Array().unwrap(), 1e-5f);
            assertEquals(2L, var.numel().unwrap());
            assertEquals(2L, lse.numel().unwrap());
            assertArrayEquals(new int[] {1, 2}, Compute.tensorToU32Array(argmax).unwrap());
            assertArrayEquals(new float[] {1f, 6f, 9f, 2f, 6f, 12f}, cumsum.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {5f, 3f, 6f, 4f}, topk.values().toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {5f, 6f}, maxDim.values().toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new long[] {4, 3}, cat.shape().unwrap());
            assertArrayEquals(new long[] {2, 2, 3}, stack.shape().unwrap());
            assertArrayEquals(new long[] {2, 2}, sliced.shape().unwrap());
            assertArrayEquals(new long[] {3, 2}, permuted.shape().unwrap());
            assertArrayEquals(new float[] {3f, 1f, 6f, 2f}, selected.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {5f, 6f}, gathered.toF32Array().unwrap(), 1e-5f);
            assertEquals(5f, scattered.toF32Array().unwrap()[1], 1e-5f);
            assertEquals(6f, scattered.toF32Array().unwrap()[5], 1e-5f);
            assertArrayEquals(new float[] {1f, 0f, 3f, 0f, 4f, 0f}, where.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {1f, 0f, 1f, 1f}, tril.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new long[] {1, 3, 2, 1}, t12.shape().unwrap());
        }
    }

    @Test
    void convPoolAndVisionOps() {
        try (Tensor x1d = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {1, 1, 4}).unwrap();
             Tensor w1d = Tensor.fromF32(new float[] {1f, 1f}, new long[] {1, 1, 2}).unwrap();
             Tensor b1d = Tensor.fromF32(new float[] {0.5f}, new long[] {1}).unwrap();
             Tensor y1d = Compute.conv1d(x1d, w1d, b1d, 1L, 0L, 1L, 1L).unwrap()) {
            assertArrayEquals(new float[] {3.5f, 5.5f, 7.5f}, y1d.toF32Array().unwrap(), 1e-5f);
        }

        try (Tensor x2d = Tensor.fromF32(
                     new float[] {1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f}, new long[] {1, 1, 3, 3}).unwrap();
             Tensor w2d = Tensor.fromF32(new float[] {1f, 0f, 0f, 1f}, new long[] {1, 1, 2, 2}).unwrap();
             Tensor y2d = Compute.conv2d(x2d, w2d, null, 1L, 1L, 0L, 0L, 1L, 1L, 1L).unwrap();
             ValueIndexPair mp = Compute.maxPool2d(x2d, 2L, 2L, 1L, 1L, 0L, 0L).unwrap();
             Tensor ap = Compute.avgPool2d(x2d, 2L, 2L, 1L, 1L, 0L, 0L).unwrap();
             Tensor aap = Compute.adaptiveAvgPool2d(x2d, 1L, 1L).unwrap();
             Tensor interp = Compute.interpolate2d(x2d, 6L, 6L, InterpolateMode.BILINEAR, false).unwrap();
             Tensor padded = Compute.pad2d(x2d, 1L, 1L, 1L, 1L, PadMode.ZERO).unwrap();
             Tensor ct2d = Compute.convTranspose2d(y2d, w2d, null, 1L, 1L, 0L, 0L).unwrap()) {
            assertArrayEquals(new float[] {6f, 8f, 12f, 14f}, y2d.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {5f, 6f, 8f, 9f}, mp.values().toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {3f, 4f, 6f, 7f}, ap.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {5f}, aap.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new long[] {1, 1, 6, 6}, interp.shape().unwrap());
            assertArrayEquals(new long[] {1, 1, 5, 5}, padded.shape().unwrap());
            assertArrayEquals(new long[] {1, 1, 3, 3}, ct2d.shape().unwrap());
        }

        try (Tensor x3d = Tensor.onesF32(new long[] {1, 1, 2, 2, 2}).unwrap();
             Tensor w3d = Tensor.onesF32(new long[] {1, 1, 2, 2, 2}).unwrap();
             Tensor y3d = Compute.conv3d(x3d, w3d, null, 1L, 1L, 1L, 0L, 0L, 0L).unwrap()) {
            assertArrayEquals(new float[] {8f}, y3d.toF32Array().unwrap(), 1e-5f);
        }
    }

    @Test
    void sdpaFlashAttnDispatchRopeSsmQuantSnnMoeFft() {
        assertEquals("float32", Compute.promoteDtypes("f16", "f32").unwrap());
        String faVer = Compute.resolveFlashAttnVersion(9, 0, null).unwrap();
        assertFalse(faVer.isBlank());

        float[] qkv = {
            1f, 0f, 0f, 1f,
            0f, 1f, 1f, 0f
        };
        try (Tensor q = Tensor.fromF32(qkv, new long[] {1, 1, 2, 4}).unwrap();
             Tensor k = Tensor.fromF32(qkv, new long[] {1, 1, 2, 4}).unwrap();
             Tensor v = Tensor.fromF32(qkv, new long[] {1, 1, 2, 4}).unwrap();
             SdpaOutput sdpa = Compute.sdpa(q, k, v, true).unwrap();
             FlashAttnOutput fa = Compute.dispatchFlashAttn(
                     q, k, v, true, 0.5f, 0L, 0.0f, false, null).unwrap();
             Tensor roped = Compute.rope(q, 10000.0f, 0L).unwrap();
             Tensor ropeBack = Compute.ropeBwd(roped, 10000.0f, 0L).unwrap()) {
            assertArrayEquals(new long[] {1, 1, 2, 4}, sdpa.output().shape().unwrap());
            assertArrayEquals(sdpa.output().toF32Array().unwrap(), fa.output().toF32Array().unwrap(), 1e-4f);
            assertNotNull(fa.receipt());
            assertFalse(fa.receipt().backendName().isBlank());
            assertFalse(fa.receipt().version().isBlank());
            assertArrayEquals(qkv, ropeBack.toF32Array().unwrap(), 1e-4f);
        }

        // Q4_0 quantized linear: in_features must be multiple of 32
        float[] xIn = new float[32];
        float[] wQ4 = new float[2 * 32];
        for (int i = 0; i < 32; i++) {
            xIn[i] = 1.0f;
            wQ4[i] = 0.5f;
            wQ4[32 + i] = -0.25f;
        }
        try (Tensor xq = Tensor.fromF32(xIn, new long[] {1, 32}).unwrap();
             Tensor yq = Compute.quantizedLinearQ4_0(xq, wQ4, 2L, 32L).unwrap()) {
            float[] yVals = yq.toF32Array().unwrap();
            assertEquals(16.0f, yVals[0], 1.5f);
            assertEquals(-8.0f, yVals[1], 1.5f);
        }

        // SNN: LIF & AELIF
        AelifParams aelifDefaults = Compute.aelifParamsDefault().unwrap();
        assertTrue(aelifDefaults.cMem() > 0f);
        assertTrue(aelifDefaults.dt() > 0f);
        try (Tensor cur = Tensor.fromF32(new float[] {2.0f, 0.1f}, new long[] {2}).unwrap();
             Tensor vPrev = Tensor.fromF32(new float[] {0.0f, 0.0f}, new long[] {2}).unwrap();
             Tensor wPrev = Tensor.fromF32(new float[] {0.0f, 0.0f}, new long[] {2}).unwrap();
             LifStepOutput lif = Compute.lifStep(cur, vPrev, 0.5f, 1.0f).unwrap();
             AelifStepOutput aelif = Compute.aelifStep(cur, vPrev, wPrev, aelifDefaults).unwrap()) {
            assertArrayEquals(new float[] {1f, 0f}, lif.spikes().toF32Array().unwrap(), 1e-5f);
            assertEquals(2L, aelif.spikes().numel().unwrap());
            assertEquals(2L, aelif.vNext().numel().unwrap());
            assertEquals(2L, aelif.wNext().numel().unwrap());
        }

        // MoE top-k permute & unpermute combine
        try (Tensor tokens = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {2, 2}).unwrap();
             Tensor srcTokens = Compute.tensorFromI32(new int[] {1, 0}, new long[] {2}).unwrap();
             Tensor permuted = Compute.moeTopkPermute(tokens, srcTokens).unwrap();
             Tensor weights = Tensor.fromF32(new float[] {1f, 1f}, new long[] {2}).unwrap();
             Tensor combined = Compute.moeUnpermuteCombine(permuted, srcTokens, weights, 2L).unwrap()) {
            assertArrayEquals(new float[] {3f, 4f, 1f, 2f}, permuted.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, combined.toF32Array().unwrap(), 1e-5f);
        }

        // 1D & 2D FFT round-trip
        Complex64[] sig = {
            new Complex64(1.0, 0.0),
            new Complex64(2.0, 0.0),
            new Complex64(3.0, 0.0),
            new Complex64(4.0, 0.0)
        };
        Complex64[] freq = Compute.fft1d(sig, false).unwrap();
        Complex64[] roundTrip = Compute.fft1d(freq, true).unwrap();
        for (int i = 0; i < sig.length; i++) {
            assertEquals(sig[i].re(), roundTrip[i].re(), 1e-6);
            assertEquals(sig[i].im(), roundTrip[i].im(), 1e-6);
        }
        Complex64[] freq2d = Compute.fft2d(sig, 2L, 2L, false).unwrap();
        Complex64[] rt2d = Compute.fft2d(freq2d, 2L, 2L, true).unwrap();
        for (int i = 0; i < sig.length; i++) {
            assertEquals(sig[i].re(), rt2d[i].re(), 1e-6);
            assertEquals(sig[i].im(), rt2d[i].im(), 1e-6);
        }

        // Parallel associative scan: 3D [B, T, D]
        try (Tensor scanA = Tensor.fromF32(new float[] {1f, 1f, 1f, 1f}, new long[] {1, 4, 1}).unwrap();
             Tensor scanB = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {1, 4, 1}).unwrap();
             Tensor scanOut = Compute.parallelAssociativeScan(scanA, scanB).unwrap()) {
            assertArrayEquals(new float[] {1f, 3f, 6f, 10f}, scanOut.toF32Array().unwrap(), 1e-5f);
        }

        // Variable-length FlashAttention: q/k/v [total_tokens, H, D], cu_seqlens [B+1] I32
        try (Tensor qv = Tensor.fromF32(qkv, new long[] {2, 1, 4}).unwrap();
             Tensor kv = Tensor.fromF32(qkv, new long[] {2, 1, 4}).unwrap();
             Tensor vv = Tensor.fromF32(qkv, new long[] {2, 1, 4}).unwrap();
             Tensor cu = Compute.tensorFromI32(new int[] {0, 2}, new long[] {2}).unwrap();
             SdpaOutput varlen = Compute.flashAttnVarlen(
                     qv, kv, vv, cu, cu, 0.0f, true, 0L, 0.0f, false).unwrap()) {
            assertArrayEquals(new long[] {2, 1, 4}, varlen.output().shape().unwrap());
        }
    }

    @Test
    void lossesForwardAndBackward() {
        try (Tensor logits = Tensor.fromF32(new float[] {2f, 0f, 0f, 2f}, new long[] {2, 2}).unwrap();
             Tensor targetsU32 = Compute.tensorFromU32(new int[] {0, 1}, new long[] {2}).unwrap();
             LossGrad ce = Compute.crossEntropyFwdBwd(logits, targetsU32).unwrap();
             Tensor logProbs = Compute.logSoftmax(logits).unwrap();
             LossGrad nll = Compute.nllLossFwdBwd(logProbs, targetsU32, -100L, LossReduction.MEAN).unwrap();
             Tensor pred = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {2, 2}).unwrap();
             Tensor target = Tensor.fromF32(new float[] {1f, 3f, 2f, 4f}, new long[] {2, 2}).unwrap();
             LossGrad mse = Compute.mseLossFwdBwd(pred, target).unwrap();
             LossGrad l1 = Compute.l1LossFwdBwd(pred, target).unwrap();
             LossGrad huber = Compute.huberLossFwdBwd(pred, target, 1.0f).unwrap();
             LossGrad smoothL1 = Compute.smoothL1LossFwdBwd(pred, target, 1.0f, LossReduction.MEAN).unwrap();
             Tensor bceTargets = Tensor.fromF32(new float[] {1f, 0f, 0f, 1f}, new long[] {2, 2}).unwrap();
             LossGrad bce = Compute.bceWithLogitsFwdBwd(logits, bceTargets).unwrap();
             Tensor targetProbs = Tensor.fromF32(new float[] {0.5f, 0.5f, 0.5f, 0.5f}, new long[] {2, 2}).unwrap();
             LossGrad kl = Compute.klDivFwdBwd(logProbs, targetProbs).unwrap();
             Tensor ySign = Tensor.fromF32(new float[] {1f, -1f}, new long[] {2}).unwrap();
             LossTwoGrads cosLoss = Compute.cosineEmbeddingLossFwdBwd(pred, target, ySign, 0.0f, 1e-6f).unwrap();
             Tensor mr1 = Tensor.fromF32(new float[] {2f, 1f}, new long[] {2}).unwrap();
             Tensor mr2 = Tensor.fromF32(new float[] {1f, 2f}, new long[] {2}).unwrap();
             LossTwoGrads mrLoss = Compute.marginRankingLossFwdBwd(mr1, mr2, ySign, 0.5f).unwrap();
             TripletLossGrads triLoss = Compute.tripletMarginLossFwdBwd(pred, target, logits, 1.0f, 1e-6f).unwrap()) {
            assertEquals(ce.loss(), nll.loss(), 1e-5f);
            assertEquals(0.5f, mse.loss(), 1e-5f);
            assertEquals(0.5f, l1.loss(), 1e-5f);
            assertTrue(huber.loss() > 0f);
            assertTrue(smoothL1.loss() > 0f);
            assertTrue(bce.loss() > 0f);
            assertTrue(Float.isFinite(kl.loss()));
            assertTrue(Float.isFinite(cosLoss.loss()));
            assertTrue(Float.isFinite(mrLoss.loss()));
            assertTrue(Float.isFinite(triLoss.loss()));
        }
    }

    @Test
    void backwardKernelsCoverage() {
        try (Tensor x = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {1, 4}).unwrap();
             Tensor dy = Tensor.onesF32(new long[] {1, 4}).unwrap();
             Tensor dxUnary = Compute.unaryMathBwd(dy, x, UnaryMathOp.POW_SCALAR, 2.0f, 0.0f).unwrap();
             Tensor dxAct = Compute.activationBwd(dy, x, ActivationOp.RELU, 0.0f, 0.0f).unwrap();
             Tensor b = Tensor.fromF32(new float[] {2f, 2f, 2f, 2f}, new long[] {1, 4}).unwrap();
             BinaryBwdOutput binBwd = Compute.binaryBroadcastBwd(dy, x, b, BinaryOp.MUL).unwrap();
             Tensor w = Tensor.onesF32(new long[] {4}).unwrap();
             Tensor beta = Tensor.zerosF32(new long[] {4}).unwrap();
             LayerNormOutput ln = Compute.layernorm(x, w, beta, 1e-5f).unwrap();
             NormBwdOutput lnBwd = Compute.layernormBwd(dy, x, w, ln.mean(), ln.rstd()).unwrap();
             RmsNormOutput rms = Compute.rmsnorm(x, w, 1e-5f).unwrap();
             RmsNormBwdOutput rmsBwd = Compute.rmsnormBwd(dy, x, w, rms.rstd()).unwrap();
             Tensor sm = x.softmax().unwrap();
             Tensor smBwd = Compute.softmaxBwd(dy, sm).unwrap();
             Tensor lsm = Compute.logSoftmax(x).unwrap();
             Tensor lsmBwd = Compute.logSoftmaxBwd(dy, lsm).unwrap();
             GatedBwdOutput swiBwd = Compute.swigluBwd(dy, x, b).unwrap();
             GatedBwdOutput gegBwd = Compute.gegluBwd(dy, x, b).unwrap()) {
            assertArrayEquals(new float[] {2f, 4f, 6f, 8f}, dxUnary.toF32Array().unwrap(), 1e-4f);
            assertArrayEquals(new float[] {1f, 1f, 1f, 1f}, dxAct.toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {2f, 2f, 2f, 2f}, binBwd.da().toF32Array().unwrap(), 1e-5f);
            assertArrayEquals(new float[] {1f, 2f, 3f, 4f}, binBwd.db().toF32Array().unwrap(), 1e-5f);
            assertEquals(4L, lnBwd.dx().numel().unwrap());
            assertEquals(4L, rmsBwd.dx().numel().unwrap());
            assertEquals(4L, smBwd.numel().unwrap());
            assertEquals(4L, lsmBwd.numel().unwrap());
            assertEquals(4L, swiBwd.dGate().numel().unwrap());
            assertEquals(4L, gegBwd.dUp().numel().unwrap());
        }

        // SDPA backward, Conv1D/2D backward, Embedding backward, SSM scan forward+backward
        float[] qkv = {1f, 0f, 0f, 1f, 0f, 1f, 1f, 0f};
        try (Tensor q = Tensor.fromF32(qkv, new long[] {1, 1, 2, 4}).unwrap();
             Tensor k = Tensor.fromF32(qkv, new long[] {1, 1, 2, 4}).unwrap();
             Tensor v = Tensor.fromF32(qkv, new long[] {1, 1, 2, 4}).unwrap();
             SdpaOutput sdpa = Compute.sdpa(q, k, v, false).unwrap();
             Tensor doT = Tensor.onesF32(new long[] {1, 1, 2, 4}).unwrap();
             SdpaBwdOutput sdpaBwd = Compute.sdpaBwd(doT, q, k, v, sdpa.output(), sdpa.lse(), false).unwrap()) {
            assertArrayEquals(new long[] {1, 1, 2, 4}, sdpaBwd.dq().shape().unwrap());
            assertArrayEquals(new long[] {1, 1, 2, 4}, sdpaBwd.dk().shape().unwrap());
            assertArrayEquals(new long[] {1, 1, 2, 4}, sdpaBwd.dv().shape().unwrap());
        }

        try (Tensor x1d = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {1, 1, 4}).unwrap();
             Tensor w1d = Tensor.fromF32(new float[] {1f, 1f}, new long[] {1, 1, 2}).unwrap();
             Tensor dy1d = Tensor.onesF32(new long[] {1, 1, 3}).unwrap();
             ConvBwdOutput c1b = Compute.conv1dBwd(dy1d, x1d, w1d, false, 1L, 0L, 1L, 1L).unwrap();
             Tensor x2d = Tensor.onesF32(new long[] {1, 1, 3, 3}).unwrap();
             Tensor w2d = Tensor.onesF32(new long[] {1, 1, 2, 2}).unwrap();
             Tensor dy2d = Tensor.onesF32(new long[] {1, 1, 2, 2}).unwrap();
             ConvBwdOutput c2b = Compute.conv2dBwd(dy2d, x2d, w2d, true, 1L, 1L, 0L, 0L, 1L, 1L, 1L).unwrap();
             Tensor xGn = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f}, new long[] {1, 2, 2, 2}).unwrap();
             Tensor gGn = Tensor.onesF32(new long[] {2}).unwrap();
             Tensor bGn = Tensor.zerosF32(new long[] {2}).unwrap();
             LayerNormOutput gnOut = Compute.groupnorm(xGn, gGn, bGn, 2L, 1e-5f).unwrap();
             Tensor dyGn = Tensor.onesF32(new long[] {1, 2, 2, 2}).unwrap();
             NormBwdOutput gnBwd = Compute.groupnormBwd(dyGn, xGn, gGn, gnOut.mean(), gnOut.rstd(), 2L).unwrap();
             Tensor doutEmb = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {2, 2}).unwrap();
             Tensor ids = Compute.tensorFromU32(new int[] {0, 0}, new long[] {2}).unwrap();
             Tensor dTable = Compute.embeddingBwd(doutEmb, ids, 3L).unwrap()) {
            assertArrayEquals(new long[] {1, 1, 4}, c1b.dx().shape().unwrap());
            assertNull(c1b.db());
            assertArrayEquals(new long[] {1, 1, 3, 3}, c2b.dx().shape().unwrap());
            assertNotNull(c2b.db());
            assertArrayEquals(new long[] {1, 2, 2, 2}, gnBwd.dx().shape().unwrap());
            assertArrayEquals(new float[] {4f, 6f, 0f, 0f, 0f, 0f}, dTable.toF32Array().unwrap(), 1e-5f);
        }

        // SSM scan fwd + bwd: x [B, L, D], a [B, L, D, N], b_in [B, L, D, N], c_out [B, L, D, N]
        try (Tensor xSsm = Tensor.onesF32(new long[] {1, 2, 2}).unwrap();
             Tensor aSsm = Tensor.fromF32(
                     new float[] {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f},
                     new long[] {1, 2, 2, 2}).unwrap();
             Tensor bSsm = Tensor.onesF32(new long[] {1, 2, 2, 2}).unwrap();
             Tensor cSsm = Tensor.onesF32(new long[] {1, 2, 2, 2}).unwrap();
             SsmScanOutput ssmOut = Compute.ssmScan(xSsm, aSsm, bSsm, cSsm).unwrap();
             Tensor dySsm = Tensor.onesF32(new long[] {1, 2, 2}).unwrap();
             SsmScanBwdOutput ssmBwd = Compute.ssmScanBwd(
                     dySsm, xSsm, aSsm, bSsm, cSsm, ssmOut.hiddenStates()).unwrap()) {
            assertArrayEquals(new long[] {1, 2, 2}, ssmOut.y().shape().unwrap());
            assertArrayEquals(new long[] {1, 2, 2}, ssmBwd.dx().shape().unwrap());
            assertArrayEquals(new long[] {1, 2, 2, 2}, ssmBwd.da().shape().unwrap());
        }
    }

    @Test
    void philoxGeneratorRaiiLifecycleDeterminismAndStatelessRng() {
        ComputeGenerator gen = Compute.newGenerator(12345L).unwrap();
        try {
            assertTrue(gen.isValid());
            assertEquals(12345L, gen.seed().unwrap());

            float[] u1;
            try (Tensor t1 = gen.uniformF32(new long[] {4}).unwrap()) {
                u1 = t1.toF32Array().unwrap();
                for (float v : u1) {
                    assertTrue(v >= 0.0f && v < 1.0f);
                }
            }

            // Reseed reproduces exact same Philox sequence
            assertTrue(gen.reseed(12345L).isOk());
            try (Tensor t2 = gen.uniformF32(new long[] {4}).unwrap()) {
                assertArrayEquals(u1, t2.toF32Array().unwrap(), 0.0f);
            }

            try (ComputeGenerator child = gen.fork(7L).unwrap();
                 Tensor n = child.randnF32(new long[] {4}).unwrap();
                 Tensor probs = Tensor.fromF32(new float[] {0f, 1f, 0f, 1f}, new long[] {4}).unwrap();
                 Tensor bern = child.bernoulliF32(probs).unwrap()) {
                assertEquals(4L, n.numel().unwrap());
                assertArrayEquals(new float[] {0f, 1f, 0f, 1f}, bern.toF32Array().unwrap(), 0.0f);
                int[] cat = child.multinomialRows(new float[] {0f, 1f, 1f, 0f}, 2L, 2L, 1L, true).unwrap();
                assertArrayEquals(new int[] {1, 0}, cat);
            }
        } finally {
            gen.close();
        }
        // Idempotent double close + post-close null-pointer trap
        gen.close();
        assertFalse(gen.isValid());
        SynopResult<Long> seedAfterClose = gen.seed();
        assertTrue(seedAfterClose.isErr());
        assertEquals(SynopStatus.ERR_NULL_POINTER, seedAfterClose.error().status());

        // Stateless RNG helpers + Gumbel-Max greedy sampling
        try (Tensor r1 = Compute.randTensor(null, 99L, new long[] {4}).unwrap();
             Tensor r2 = Compute.randTensor(null, 99L, new long[] {4}).unwrap();
             Tensor rn = Compute.randnTensor(null, 99L, new long[] {4}).unwrap();
             Tensor probs = Tensor.fromF32(new float[] {1f, 0f}, new long[] {2}).unwrap();
             Tensor bt = Compute.bernoulliTensor(null, 99L, probs).unwrap()) {
            assertArrayEquals(r1.toF32Array().unwrap(), r2.toF32Array().unwrap(), 0.0f);
            assertEquals(4L, rn.numel().unwrap());
            assertArrayEquals(new float[] {1f, 0f}, bt.toF32Array().unwrap(), 0.0f);
        }
        int[] mRows = Compute.multinomialRows(null, 77L, new float[] {0f, 1f}, 1L, 2L, 1L, true).unwrap();
        assertArrayEquals(new int[] {1}, mRows);

        GumbelSample greedy = Compute.sampleGumbelMaxLogits(
                new float[] {0.1f, 5.0f, 0.2f}, 0.0f, false, 0, 42L).unwrap();
        assertEquals(1, greedy.token());
        assertTrue(greedy.prob() > 0.9f);
    }

    @Test
    void fusedOptimizersNormScaleAndKernelCatalog() {
        try (Tensor param = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {4}).unwrap();
             Tensor grad = Tensor.fromF32(new float[] {0.5f, 0.5f, 0.5f, 0.5f}, new long[] {4}).unwrap();
             Tensor m = Tensor.zerosF32(new long[] {4}).unwrap();
             Tensor v = Tensor.zerosF32(new long[] {4}).unwrap()) {
            assertEquals(30.0, Compute.l2NormSqF32(param).unwrap(), 1e-4);
            assertTrue(Compute.adamwStep(param, grad, m, v, 0.1f, 0.9f, 0.999f, 1e-8f, 0.01f, 1).isOk());
            float[] updated = param.toF32Array().unwrap();
            assertTrue(updated[0] < 1.0f);

            assertTrue(Compute.adamFusedStep(
                    param, grad, m, v, null, 0.01f, 0.9f, 0.999f, 1e-8f, 0.0f, true, 2).isOk());
            assertTrue(Compute.scaleInplaceF32(param, 2.0f).isOk());
        }

        try (Tensor p = Tensor.fromF32(new float[] {2f, 2f}, new long[] {2}).unwrap();
             Tensor g = Tensor.fromF32(new float[] {1f, 1f}, new long[] {2}).unwrap();
             Tensor vel = Tensor.zerosF32(new long[] {2}).unwrap()) {
            assertTrue(Compute.sgdFusedStep(p, g, vel, 0.1f, 0.9f, 0.0f, 0.0f, false, 1).isOk());
            assertEquals(1.9f, p.toF32Array().unwrap()[0], 1e-5f);
        }

        // Additional fused optimizers: RMSProp, Adagrad, Adadelta, NAdam, RAdam, Lion, Adafactor
        try (Tensor p = Tensor.fromF32(new float[] {1f, 2f, 3f, 4f}, new long[] {2, 2}).unwrap();
             Tensor g = Tensor.fromF32(new float[] {0.1f, 0.2f, 0.3f, 0.4f}, new long[] {2, 2}).unwrap();
             Tensor s1 = Tensor.zerosF32(new long[] {2, 2}).unwrap();
             Tensor s2 = Tensor.zerosF32(new long[] {2, 2}).unwrap();
             Tensor s3 = Tensor.zerosF32(new long[] {2, 2}).unwrap();
             Tensor vRow = Tensor.zerosF32(new long[] {2}).unwrap();
             Tensor vCol = Tensor.zerosF32(new long[] {2}).unwrap()) {
            assertTrue(Compute.rmspropFusedStep(p, g, s1, s2, s3, 0.01f, 0.99f, 1e-8f, 0f, 0f, false).isOk());
            assertTrue(Compute.adagradFusedStep(p, g, s1, 0.01f, 0f, 0f, 1e-8f, 1).isOk());
            assertTrue(Compute.adadeltaFusedStep(p, g, s1, s2, 1.0f, 0.9f, 1e-6f, 0f).isOk());
            assertTrue(Compute.nadamFusedStep(
                    p, g, s1, s2, 0.01f, 0.9f, 0.999f, 1e-8f, 0f, 0.9f, 0.9f, 0.9f, 0.81f, 1).isOk());
            assertTrue(Compute.radamFusedStep(p, g, s1, s2, 0.01f, 0.9f, 0.999f, 1e-8f, 0f, 1).isOk());
            assertTrue(Compute.lionFusedStep(p, g, s1, 0.01f, 0.9f, 0.99f, 0f).isOk());
            assertTrue(Compute.adafactorStep(p, g, vRow, vCol, 0.01f, 0.8f, 1e-30f, 1.0f, 0f).isOk());
        }

        ComputeKernelCatalog catalog = Compute.kernelCatalog().unwrap();
        assertEquals(331, catalog.pubUseSymbolCount());
        assertTrue(catalog.flashAttnCudaSrcBytes() > 0);
        assertTrue(catalog.audioVision3dCudaSrcBytes() > 0);
        assertTrue(catalog.denseTensorBytes() > 0);
        assertTrue(catalog.quantizedQ4_0Bytes() > 0);
        assertTrue(catalog.generatorBytes() > 0);
        assertTrue(catalog.generatorStateBytes() > 0);
        assertTrue(catalog.broadcastPlanBytes() > 0);
        assertTrue(catalog.numericStatusBytes() > 0);
        assertTrue(catalog.typedTensorFiniteBytes() > 0);
        assertTrue(catalog.typedTensorMaskSafeBytes() > 0);
        assertTrue(catalog.cachingAllocatorBytes() > 0);
    }

    @Test
    void fp8FusedDecodeGgufAndGroupInt4WorkLive() {
        long[] dims2x256 = {2L, 256L};
        float[] wData = new float[512];
        float[] xData = new float[512];
        for (int i = 0; i < 512; i++) {
            wData[i] = ((i % 37) - 18) * 0.05f;
            xData[i] = ((i % 19) - 9) * 0.03f;
        }
        float[] biasData = {0.25f, -0.5f};
        float[] ones256 = new float[256];
        for (int i = 0; i < 256; i++) {
            ones256[i] = 1.0f;
        }

        try (Tensor w = Tensor.fromF32Finite(wData, dims2x256).unwrap();
             Tensor x = Tensor.fromF32Finite(xData, dims2x256).unwrap();
             Tensor bias = Tensor.fromF32Finite(biasData, new long[] {2L}).unwrap();
             Tensor gamma = Tensor.fromF32Finite(ones256, new long[] {256L}).unwrap()) {

            // 1-2. FP8 E4M3 quantize + scaled linear
            try (Fp8QuantizedWeight qFp8 = Compute.quantizeFp8E4M3(w, true).unwrap();
                 Tensor yNoBias = Compute.fp8ScaledLinear(x, qFp8.weightFp8(), qFp8.scale(), false, null).unwrap();
                 Tensor yBias = Compute.fp8ScaledLinear(x, qFp8.weightFp8(), qFp8.scale(), false, bias).unwrap()) {
                assertTrue(yNoBias.assertFinite().isOk());
                assertTrue(yBias.assertFinite().isOk());
                float[] v0 = yNoBias.toF32Array().unwrap();
                float[] v1 = yBias.toF32Array().unwrap();
                assertEquals(4, v0.length);
                assertEquals(0.25f, v1[0] - v0[0], 1e-4f);
                assertEquals(-0.5f, v1[1] - v0[1], 1e-4f);
            }
            try (Fp8QuantizedWeight qFp8Tensor = Compute.quantizeFp8E4M3(w, false).unwrap()) {
                assertEquals(1L, qFp8Tensor.scale().numel().unwrap());
            }

            // 3. Fused Residual + RMSNorm
            try (FusedResidualRmsNormOutput fusedNorm = Compute.fusedResidualRmsNorm(x, w, gamma, 1e-6f).unwrap()) {
                assertTrue(fusedNorm.residual().assertFinite().isOk());
                assertTrue(fusedNorm.normed().assertFinite().isOk());
                assertEquals(xData[0] + wData[0], fusedNorm.residual().toF32Array().unwrap()[0], 1e-5f);
            }

            // 4. Fused SiLU-Mul
            try (Tensor siluMul = Compute.fusedSiluMul(x, w).unwrap()) {
                assertTrue(siluMul.assertFinite().isOk());
                float expected0 = (float) (xData[0] / (1.0 + Math.exp(-xData[0]))) * wData[0];
                assertEquals(expected0, siluMul.toF32Array().unwrap()[0], 1e-5f);
            }

            // 5-7 & 10. GGUF Q4_K & Q8_0 pack + dequantize + linear
            try (Tensor rawQ4k = Compute.ggufPackQ4K(w).unwrap();
                 Tensor rawQ80 = Compute.ggufPackQ8_0(w).unwrap();
                 Tensor dqQ80 = Compute.ggufDequantize(rawQ80, 2L, 256L, GgufScheme.Q8_0).unwrap();
                 Tensor dqQ4k = Compute.ggufDequantize(rawQ4k, 2L, 256L, GgufScheme.Q4_K).unwrap();
                 Tensor yQ4k = Compute.ggufLinear(x, rawQ4k, 2L, 256L, GgufScheme.Q4_K, null).unwrap();
                 Tensor yQ80Bias = Compute.ggufLinear(x, rawQ80, 2L, 256L, GgufScheme.Q8_0, bias).unwrap()) {
                assertTrue(dqQ80.assertFinite().isOk());
                assertTrue(dqQ4k.assertFinite().isOk());
                assertTrue(yQ4k.assertFinite().isOk());
                assertTrue(yQ80Bias.assertFinite().isOk());
                assertEquals(512L, dqQ80.numel().unwrap());
                assertEquals(512L, dqQ4k.numel().unwrap());
                assertEquals(4L, yQ4k.numel().unwrap());
                assertEquals(4L, yQ80Bias.numel().unwrap());
            }

            // 8-9. Group-INT4 pack (asymmetric & symmetric) + linear
            try (GroupInt4PackedWeight asym = Compute.groupInt4Pack(w, 64L, false).unwrap()) {
                assertNotNull(asym.qzeros());
                try (Tensor yAsym = Compute.groupInt4Linear(
                        x, asym.qweight(), asym.scales(), asym.qzeros(), 64L, bias).unwrap()) {
                    assertTrue(yAsym.assertFinite().isOk());
                    assertEquals(4L, yAsym.numel().unwrap());
                }
            }
            try (GroupInt4PackedWeight sym = Compute.groupInt4Pack(w, 64L, true).unwrap()) {
                assertNull(sym.qzeros());
                try (Tensor ySym = Compute.groupInt4Linear(
                        x, sym.qweight(), sym.scales(), null, 64L, null).unwrap()) {
                    assertTrue(ySym.assertFinite().isOk());
                    assertEquals(4L, ySym.numel().unwrap());
                }
            }

            assertTrue(Compute.fusedSiluMul(null, w).isErr());
        }
    }

    @Test
    void gdpAdaLnAndAdaptiveDeltaWorkLive() {
        // 1. Householder Gated DeltaProduct (GDP) recurrence with n_h = 3
        long bSz = 1L, sLen = 2L, nH = 3L, hK = 1L, hV = 2L, dK = 2L, dV = 2L;
        float[] qData = new float[(int) (bSz * sLen * hK * dK)];
        for (int i = 0; i < qData.length; i++) {
            qData[i] = 0.25f * (i + 1);
        }
        float[] kData = new float[(int) (bSz * sLen * nH * hK * dK)];
        for (int i = 0; i < kData.length; i++) {
            kData[i] = 0.15f * ((i % 7) - 3);
        }
        float[] vData = new float[(int) (bSz * sLen * nH * hV * dV)];
        for (int i = 0; i < vData.length; i++) {
            vData[i] = 0.2f * ((i % 5) - 2);
        }
        float[] aData = {0.1f, -0.2f, 0.3f, -0.1f};
        float[] bData = new float[(int) (bSz * sLen * nH * hV)];
        for (int i = 0; i < bData.length; i++) {
            bData[i] = -0.4f + 0.15f * i;
        }
        float[] aLogData = {-0.5f, -0.3f};
        float[] dtBiasData = {0.05f, -0.05f};
        long[] stateDims = {bSz, hV, dK, dV};

        try (Tensor q = Tensor.fromF32Finite(qData, new long[] {bSz, sLen, hK, dK}).unwrap();
             Tensor k = Tensor.fromF32Finite(kData, new long[] {bSz, sLen, nH, hK, dK}).unwrap();
             Tensor v = Tensor.fromF32Finite(vData, new long[] {bSz, sLen, nH, hV, dV}).unwrap();
             Tensor a = Tensor.fromF32Finite(aData, new long[] {bSz, sLen, hV}).unwrap();
             Tensor b = Tensor.fromF32Finite(bData, new long[] {bSz, sLen, nH, hV}).unwrap();
             Tensor aLog = Tensor.fromF32Finite(aLogData, new long[] {hV}).unwrap();
             Tensor dtBias = Tensor.fromF32Finite(dtBiasData, new long[] {hV}).unwrap();
             Tensor statePos = Tensor.zerosF32(stateDims).unwrap();
             Tensor stateNeg = Tensor.zerosF32(stateDims).unwrap();
             Tensor outPos = Compute.gatedDeltaProductRecurrence(
                     q, k, v, a, b, aLog, dtBias, false, statePos).unwrap();
             Tensor outNeg = Compute.gatedDeltaProductRecurrence(
                     q, k, v, a, b, aLog, dtBias, true, stateNeg).unwrap()) {
            assertTrue(outPos.assertFinite().isOk());
            assertTrue(outNeg.assertFinite().isOk());
            float[] yPos = outPos.toF32Array().unwrap();
            float[] yNeg = outNeg.toF32Array().unwrap();
            float[] sPos = statePos.toF32Array().unwrap();
            float[] sNeg = stateNeg.toF32Array().unwrap();
            assertEquals((int) (bSz * sLen * hV * dV), yPos.length);
            assertEquals(yPos.length, yNeg.length);

            boolean sPosNonZero = false;
            boolean sNegNonZero = false;
            for (int i = 0; i < sPos.length; i++) {
                if (Math.abs(sPos[i]) > 1e-6f) {
                    sPosNonZero = true;
                }
                if (Math.abs(sNeg[i]) > 1e-6f) {
                    sNegNonZero = true;
                }
            }
            assertTrue(sPosNonZero);
            assertTrue(sNegNonZero);

            boolean eigvalDiff = false;
            for (int i = 0; i < yPos.length; i++) {
                if (Math.abs(yPos[i] - yNeg[i]) > 1e-5f) {
                    eigvalDiff = true;
                }
            }
            assertTrue(eigvalDiff);

            // Alias & null rejection
            assertTrue(Compute.gatedDeltaProductRecurrence(
                    q, k, v, a, b, aLog, dtBias, false, q).isErr());
            assertTrue(Compute.gatedDeltaProductRecurrence(
                    null, k, v, a, b, aLog, dtBias, false, statePos).isErr());
        }

        // 2. AdaLN-RMSNorm identity & nonzero modulation
        float[] xData = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 1.5f, -0.5f, 2.5f};
        float[] wData = {1.0f, 0.5f, 1.5f, 2.0f};
        float[] zero4 = {0.0f, 0.0f, 0.0f, 0.0f};
        float[] scData = {0.2f, -0.1f, 0.5f, 0.0f};
        float[] shData = {0.1f, -0.2f, 0.3f, -0.4f};
        try (Tensor x = Tensor.fromF32Finite(xData, new long[] {2L, 4L}).unwrap();
             Tensor w = Tensor.fromF32Finite(wData, new long[] {4L}).unwrap();
             Tensor z4 = Tensor.fromF32Finite(zero4, new long[] {4L}).unwrap();
             Tensor sc = Tensor.fromF32Finite(scData, new long[] {4L}).unwrap();
             Tensor sh = Tensor.fromF32Finite(shData, new long[] {4L}).unwrap();
             RmsNormOutput rms = Compute.rmsnorm(x, w, 1e-6f).unwrap();
             Tensor yId = Compute.adalnRmsnorm(x, w, z4, z4, 1e-6f).unwrap();
             Tensor yMod = Compute.adalnRmsnorm(x, w, sc, sh, 1e-6f).unwrap()) {
            float[] vRms = rms.y().toF32Array().unwrap();
            float[] vId = yId.toF32Array().unwrap();
            float[] vMod = yMod.toF32Array().unwrap();
            for (int i = 0; i < 8; i++) {
                assertEquals(vRms[i], vId[i], 1e-6f);
                float expected = vRms[i] * (1.0f + scData[i % 4]) + shData[i % 4];
                assertEquals(expected, vMod[i], 1e-5f);
            }
            assertTrue(Compute.adalnRmsnorm(x, w, sc, sh, -1e-5f).isErr());
            assertTrue(Compute.adalnRmsnorm(x, w, sc, sh, Float.NaN).isErr());
        }

        // 3. Adaptive-Delta gated state update exact formula
        float[] stateV = {1.0f, -0.5f, 2.0f, 0.25f, -1.0f, 0.75f};
        float[] propV = {3.0f, 1.5f, -2.0f, 2.25f, 1.0f, -0.25f};
        float[] gateV = {0.0f, 1.0f};
        float[] alphaV = {0.5f, -0.25f, 1.2f};
        try (Tensor sT = Tensor.fromF32Finite(stateV, new long[] {2L, 3L}).unwrap();
             Tensor pT = Tensor.fromF32Finite(propV, new long[] {2L, 3L}).unwrap();
             Tensor gT = Tensor.fromF32Finite(gateV, new long[] {2L, 1L}).unwrap();
             Tensor aT = Tensor.fromF32Finite(alphaV, new long[] {3L}).unwrap();
             Tensor updated = Compute.adaptiveDeltaStateUpdate(sT, pT, gT, aT).unwrap()) {
            float[] uVals = updated.toF32Array().unwrap();
            for (int row = 0; row < 2; row++) {
                float sig = (float) (1.0 / (1.0 + Math.exp(-gateV[row])));
                for (int col = 0; col < 3; col++) {
                    int idx = row * 3 + col;
                    float sp = (float) Math.log(1.0 + Math.exp(alphaV[col]));
                    float expected = stateV[idx] + sig * sp * (propV[idx] - stateV[idx]);
                    assertEquals(expected, uVals[idx], 1e-5f);
                }
            }
            assertTrue(Compute.adaptiveDeltaStateUpdate(null, pT, gT, aT).isErr());
        }
    }
}
