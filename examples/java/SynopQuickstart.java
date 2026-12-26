import java.util.Locale;
import rs.synop.SynopRuntime;
import rs.synop.compute.Compute;
import rs.synop.compute.ComputeOutputs.Fp8QuantizedWeight;
import rs.synop.core.Tensor;
import rs.synop.core.TypedTensor;
import rs.synop.core.TypedTensor.FiniteState;
import rs.synop.core.TypedTensor.MaskSafeState;
import rs.synop.nn.Nn;
import rs.synop.nn.NnEnums.DLoopConfidenceMetric;
import rs.synop.rl.Rl;
import rs.synop.rl.RlEnums.DepthDistillationDivergence;
import rs.synop.rl.RlEnums.DepthDistillationMode;
import rs.synop.rl.RlEnums.ProperScoringRule;
import rs.synop.rl.RlStructs.CalibratedDecisionLossOutput;
import rs.synop.rl.RlStructs.DepthDistillationOutput;
import rs.synop.serve.RecurrentKvCacheMode;
import rs.synop.serve.Serve;
import rs.synop.serve.ServeOutputs.DecisionScoreResult;
import rs.synop.serve.ServeOutputs.EscalationResult;
import rs.synop.translate.SynopTranslate;

/**
 * SynOP Java 23 Panama FFM End-to-End Quickstart (zero external JARs, try-with-resources RAII).
 *
 * <p>Compile &amp; run:
 * <pre>
 *   CUDA_VISIBLE_DEVICES= javac -Xlint:all -Werror \
 *     -cp jvm/synop-java/build/classes/java/main -d /tmp/synop_java_ex \
 *     examples/java/SynopQuickstart.java
 *   CUDA_VISIBLE_DEVICES= SYNOP_FFI_LIB_PATH=$PWD/target/release/libsynop_ffi.so \
 *     java --enable-native-access=ALL-UNNAMED \
 *     -cp /tmp/synop_java_ex:jvm/synop-java/build/classes/java/main SynopQuickstart
 * </pre>
 */
public final class SynopQuickstart {
    private SynopQuickstart() {}

    private static float[] fillWave(int len, float seed, float bias, float scale) {
        float[] dst = new float[len];
        for (int i = 0; i < len; i++) {
            dst[i] = (float) (Math.sin((i + 1) * 0.37 + seed) * scale + bias);
        }
        return dst;
    }

    public static void main(String[] args) {
        Locale.setDefault(Locale.ROOT);
        System.out.printf(
                "=== SynOP Java 23 Panama FFM Quickstart (version=%s, abi=0x%08x, coreOps=%d, backends=%s) ===%n",
                SynopRuntime.version(),
                SynopRuntime.abiVersion(),
                SynopRuntime.coreOpCount(),
                SynopRuntime.targetBackends().unwrap());

        // 1. Zero-Cost Phantom Typestate: TypedTensor<FiniteState> + MaskSafeState Softmax
        try (TypedTensor<FiniteState> scores = TypedTensor.fromF32Finite(
                        new float[] {0.5f, 1.2f, -0.3f, 0.1f, 0.8f, 0.4f, -0.2f, 0.3f, 1.5f},
                        new long[] {3L, 3L})
                .unwrap();
                TypedTensor<MaskSafeState> causalMask = TypedTensor.causalMaskF32(3L).unwrap();
                TypedTensor<MaskSafeState> masked =
                        TypedTensor.applyAdditiveMask(scores, causalMask).unwrap();
                TypedTensor<FiniteState> probs = TypedTensor.softmaxMaskSafe(masked).unwrap()) {
            float[] p = probs.asTensor().toF32Array().unwrap();
            System.out.printf(
                    "1. TypedTensor<Finite>+MaskSafe causal softmax [3x3]: row0=[%.4f, %.4f, %.4f], row1=[%.4f, %.4f, %.4f]%n",
                    p[0], p[1], p[2], p[3], p[4], p[5]);
        }

        // 2. Layer 1 FP8 E4M3 Quantization + Scaled Linear
        float[] wData = new float[2 * 32];
        for (int i = 0; i < wData.length; i++) {
            wData[i] = ((i % 11) - 5) * 0.05f;
        }
        float[] xData = new float[32];
        for (int i = 0; i < xData.length; i++) {
            xData[i] = ((i % 7) - 3) * 0.1f;
        }
        try (Tensor w = Tensor.fromF32(wData, new long[] {2L, 32L}).unwrap();
                Tensor x = Tensor.fromF32(xData, new long[] {1L, 32L}).unwrap();
                Fp8QuantizedWeight qFp8 = Compute.quantizeFp8E4M3(w, true).unwrap();
                Tensor yFp8 = Compute.fp8ScaledLinear(
                                x, qFp8.weightFp8(), qFp8.scale(), false, null)
                        .unwrap()) {
            float[] y = yFp8.toF32Array().unwrap();
            System.out.printf("2. FP8 E4M3 ScaledLinear [1x32 -> 1x2]: [%.5f, %.5f]%n", y[0], y[1]);
        }

        // 3. Householder Gated DeltaProduct (n_h=3) + AdaLN-RMSNorm + Adaptive-Delta
        try (Tensor qT = Tensor.fromF32(fillWave(24, 1.1f, 0.0f, 0.5f), new long[] {1L, 3L, 2L, 4L})
                        .unwrap();
                Tensor kT = Tensor.fromF32(
                                fillWave(72, 2.3f, 0.0f, 0.5f), new long[] {1L, 3L, 3L, 2L, 4L})
                        .unwrap();
                Tensor vT = Tensor.fromF32(
                                fillWave(72, 3.7f, 0.0f, 0.5f), new long[] {1L, 3L, 3L, 4L, 2L})
                        .unwrap();
                Tensor aT = Tensor.fromF32(
                                fillWave(12, 4.9f, -2.5f, 0.25f), new long[] {1L, 3L, 4L})
                        .unwrap();
                Tensor bT = Tensor.fromF32(
                                fillWave(36, 5.5f, 1.0f, 0.4f), new long[] {1L, 3L, 3L, 4L})
                        .unwrap();
                Tensor aLogT = Tensor.fromF32(
                                new float[] {-2.0f, -1.5f, -2.2f, -1.8f}, new long[] {4L})
                        .unwrap();
                Tensor dtBiasT = Tensor.fromF32(
                                new float[] {-0.8f, -1.0f, -0.5f, -1.2f}, new long[] {4L})
                        .unwrap();
                Tensor gdpState = Tensor.zerosF32(new long[] {1L, 4L, 4L, 2L}).unwrap();
                Tensor gdpOut = Compute.gatedDeltaProductRecurrence(
                                qT, kT, vT, aT, bT, aLogT, dtBiasT, true, gdpState)
                        .unwrap();
                Tensor hIn = Tensor.fromF32(
                                new float[] {0.8f, -0.4f, 1.2f, 0.3f, -0.6f, 0.9f, 0.2f, -1.1f},
                                new long[] {2L, 4L})
                        .unwrap();
                Tensor normW = Tensor.fromF32(
                                new float[] {1.0f, 1.0f, 1.0f, 1.0f}, new long[] {4L})
                        .unwrap();
                Tensor scaleT = Tensor.fromF32(
                                new float[] {0.15f, -0.10f, 0.20f, 0.05f}, new long[] {4L})
                        .unwrap();
                Tensor shiftT = Tensor.fromF32(
                                new float[] {0.02f, -0.03f, 0.01f, 0.04f}, new long[] {4L})
                        .unwrap();
                Tensor normed = Compute.adalnRmsnorm(hIn, normW, scaleT, shiftT, 1e-6f).unwrap();
                Tensor gateLogits = Tensor.fromF32(
                                new float[] {0.6f, -0.4f}, new long[] {2L, 1L})
                        .unwrap();
                Tensor baseAlpha = Tensor.fromF32(
                                new float[] {0.2f, 0.4f, -0.1f, 0.3f}, new long[] {4L})
                        .unwrap();
                Tensor loopState = Compute.adaptiveDeltaStateUpdate(
                                hIn, normed, gateLogits, baseAlpha)
                        .unwrap()) {
            float[] gdp = gdpOut.toF32Array().unwrap();
            float[] loop = loopState.toF32Array().unwrap();
            System.out.printf(
                    "3. GDP(n_h=3) out[0..2]=[%.4f, %.4f] | AdaLN+AdaptiveDelta[0..4]=[%.4f, %.4f, %.4f, %.4f]%n",
                    gdp[0], gdp[1], loop[0], loop[1], loop[2], loop[3]);
        }

        // 4. NAVER DLoop Stage Confidence + Recurrent LastLoop KV Slots
        float[] dloopProbs = {0.92f, 0.85f, 0.78f};
        float cSum = Nn.dloopStageConfidence(dloopProbs, DLoopConfidenceMetric.SUM_LOG_PROB).unwrap();
        float cMean = Nn.dloopStageConfidence(dloopProbs, DLoopConfidenceMetric.MEAN_LOG_PROB).unwrap();
        float cProd = Nn.dloopStageConfidence(dloopProbs, DLoopConfidenceMetric.PRODUCT_PROB).unwrap();
        long slotsPer = Serve.recurrentKvEffectiveSlots(RecurrentKvCacheMode.PER_LOOP, 4L).unwrap();
        long slotsLast = Serve.recurrentKvEffectiveSlots(RecurrentKvCacheMode.LAST_LOOP, 4L).unwrap();
        System.out.printf(
                "4. NAVER DLoop conf(sum=%.4f, mean=%.4f, prod=%.4f) | KV slots PerLoop=%d -> LastLoop=%d%n",
                cSum, cMean, cProd, slotsPer, slotsLast);

        // 5. Calibrated Decision Scoring & System-2 Escalation Gate
        DecisionScoreResult scored =
                Serve.scoreDecisionCandidates(new double[] {0.3, 2.4, -0.5}, 1.0, null).unwrap();
        EscalationResult gateFast =
                Serve.evaluateEscalationGate(scored.probabilities(), 0.75, 0.25, 0.60).unwrap();
        EscalationResult gateEsc =
                Serve.evaluateEscalationGate(new double[] {0.36, 0.34, 0.30}, 0.75, 0.25, 0.60)
                        .unwrap();
        System.out.printf(
                "5. Calibrated Decision best=%d conf=%.4f | fastAccept=%b, ambiguousFastAccept=%b%n",
                scored.summary().bestIndex(),
                scored.summary().confidence(),
                gateFast.fastAccepted(),
                gateEsc.fastAccepted());

        // 6. Layer 6 RLCD Proper Scoring Loss + Elastic Depth Distillation (Ladder k <- k+1)
        CalibratedDecisionLossOutput rlcd = Rl.calibratedDecisionLoss(
                        new double[] {0.6, 1.4, -0.3},
                        new double[] {0.2, 0.5, 0.1},
                        1L,
                        ProperScoringRule.HYBRID,
                        0.1,
                        1.0)
                .unwrap();
        DepthDistillationOutput dd = Rl.distillDepthStep(
                        new double[] {0.6, 1.1, -0.2, 0.1},
                        new double[] {0.4, 1.5, -0.3, 0.0},
                        new double[] {0.2, 2.0, -0.4, -0.1},
                        1L,
                        1,
                        2,
                        4,
                        1.25,
                        DepthDistillationMode.LADDER,
                        DepthDistillationDivergence.FORWARD_KL,
                        1.0,
                        0.25,
                        0.05)
                .unwrap();
        System.out.printf(
                "6. RLCD loss=%.5f (kl=%.5f) | DepthDistill(1<-2) total=%.5f, selfSpecAccept=%.4f, top1Match=%b%n",
                rlcd.result().totalLoss(),
                rlcd.result().klAnchor(),
                dd.result().totalLoss(),
                dd.result().selfSpecAcceptProb(),
                dd.result().teacherStudentTop1Match());

        // 7. SynOP Central Hub Transpiler
        String ruleJson =
                SynopTranslate.symbolThroughHubJson("pytorch", "F.silu", "jax_flax_linen").unwrap();
        System.out.printf("7. Central Hub rewrite: %s%n", ruleJson);
    }
}
