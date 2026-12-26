// SynOP C# / .NET 8 End-to-End Quickstart (Zero NuGet dependencies, RAII `using` handles).
//
// Run:
//   CUDA_VISIBLE_DEVICES= LD_LIBRARY_PATH=$PWD/target/release \
//     dotnet run --project examples/csharp/SynopQuickstart.csproj

using System;
using System.Globalization;
using SynOP;
using SynOP.Compute;
using SynOP.Core;
using SynOP.Nn;
using SynOP.Rl;
using SynOP.Serve;
using SynOP.Translate;

namespace SynopQuickstart
{
    internal static class Program
    {
        private static float[] FillWave(int len, float seed, float bias = 0.0f, float scale = 0.5f)
        {
            float[] dst = new float[len];
            for (int i = 0; i < len; i++)
            {
                dst[i] = (float)(Math.Sin((i + 1) * 0.37 + seed) * scale + bias);
            }
            return dst;
        }

        private static int Main()
        {
            CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
            string[] backends = SynopRuntime.TargetBackends().Unwrap();
            Console.WriteLine(
                $"=== SynOP C#/.NET 8 Quickstart (version={SynopRuntime.Version()}, abi=0x{SynopRuntime.AbiVersion():x8}, coreOps={SynopRuntime.CoreOpCount()}, backends=[{string.Join(",", backends)}]) ==="
            );

            // 1. Zero-Cost Phantom Typestate: TypedTensor<FiniteState> + MaskSafeState Softmax
            using TypedTensor<FiniteState> scores = TypedTensorOps.FromF32Finite(
                new float[] { 0.5f, 1.2f, -0.3f, 0.1f, 0.8f, 0.4f, -0.2f, 0.3f, 1.5f },
                new long[] { 3, 3 }
            ).Unwrap();
            using TypedTensor<MaskSafeState> causalMask = TypedTensorOps.CausalMaskF32(3).Unwrap();
            using TypedTensor<MaskSafeState> masked = scores.ApplyAdditiveMask(causalMask).Unwrap();
            using TypedTensor<FiniteState> probs = masked.SoftmaxMaskSafe().Unwrap();
            float[] pVals = probs.AsTensor.ToF32Array().Unwrap();
            Console.WriteLine(
                $"1. TypedTensor<Finite>+MaskSafe causal softmax [3x3]: row0=[{pVals[0]:F4}, {pVals[1]:F4}, {pVals[2]:F4}], row1=[{pVals[3]:F4}, {pVals[4]:F4}, {pVals[5]:F4}]"
            );

            // 2. Layer 1 FP8 E4M3 Quantization + Scaled Linear
            float[] wData = new float[2 * 32];
            for (int i = 0; i < wData.Length; i++) wData[i] = ((i % 11) - 5) * 0.05f;
            float[] xData = new float[32];
            for (int i = 0; i < xData.Length; i++) xData[i] = ((i % 7) - 3) * 0.1f;

            using Tensor w = Tensor.FromF32(wData, new long[] { 2, 32 }).Unwrap();
            using Tensor x = Tensor.FromF32(xData, new long[] { 1, 32 }).Unwrap();
            using Fp8QuantizedWeight qFp8 = SynopCompute.QuantizeFp8E4M3(w, perChannel: true).Unwrap();
            using Tensor yFp8 = SynopCompute.Fp8ScaledLinear(x, qFp8.WeightFp8, qFp8.Scale, isE5m2: false, bias: null).Unwrap();
            float[] yVals = yFp8.ToF32Array().Unwrap();
            Console.WriteLine($"2. FP8 E4M3 ScaledLinear [1x32 -> 1x2]: [{yVals[0]:F5}, {yVals[1]:F5}]");

            // 3. Householder Gated DeltaProduct (n_h=3) + AdaLN-RMSNorm + Adaptive-Delta
            using Tensor qT = Tensor.FromF32(FillWave(1 * 3 * 2 * 4, 1.1f), new long[] { 1, 3, 2, 4 }).Unwrap();
            using Tensor kT = Tensor.FromF32(FillWave(1 * 3 * 3 * 2 * 4, 2.3f), new long[] { 1, 3, 3, 2, 4 }).Unwrap();
            using Tensor vT = Tensor.FromF32(FillWave(1 * 3 * 3 * 4 * 2, 3.7f), new long[] { 1, 3, 3, 4, 2 }).Unwrap();
            using Tensor aT = Tensor.FromF32(FillWave(1 * 3 * 4, 4.9f, -2.5f, 0.25f), new long[] { 1, 3, 4 }).Unwrap();
            using Tensor bT = Tensor.FromF32(FillWave(1 * 3 * 3 * 4, 5.5f, 1.0f, 0.4f), new long[] { 1, 3, 3, 4 }).Unwrap();
            using Tensor aLogT = Tensor.FromF32(new float[] { -2.0f, -1.5f, -2.2f, -1.8f }, new long[] { 4 }).Unwrap();
            using Tensor dtBiasT = Tensor.FromF32(new float[] { -0.8f, -1.0f, -0.5f, -1.2f }, new long[] { 4 }).Unwrap();
            using Tensor gdpState = Tensor.Zeros(new long[] { 1, 4, 4, 2 }).Unwrap();
            using Tensor gdpOut = SynopCompute.GatedDeltaProductRecurrence(
                qT, kT, vT, aT, bT, aLogT, dtBiasT, allowNegEigval: true, stateInout: gdpState
            ).Unwrap();
            float[] gdpVals = gdpOut.ToF32Array().Unwrap();

            using Tensor hIn = Tensor.FromF32(new float[] { 0.8f, -0.4f, 1.2f, 0.3f, -0.6f, 0.9f, 0.2f, -1.1f }, new long[] { 2, 4 }).Unwrap();
            using Tensor normW = Tensor.FromF32(new float[] { 1.0f, 1.0f, 1.0f, 1.0f }, new long[] { 4 }).Unwrap();
            using Tensor scaleT = Tensor.FromF32(new float[] { 0.15f, -0.10f, 0.20f, 0.05f }, new long[] { 4 }).Unwrap();
            using Tensor shiftT = Tensor.FromF32(new float[] { 0.02f, -0.03f, 0.01f, 0.04f }, new long[] { 4 }).Unwrap();
            using Tensor normed = SynopCompute.AdaLnRmsNorm(hIn, normW, scaleT, shiftT, eps: 1e-6f).Unwrap();
            using Tensor gateLogits = Tensor.FromF32(new float[] { 0.6f, -0.4f }, new long[] { 2, 1 }).Unwrap();
            using Tensor baseAlpha = Tensor.FromF32(new float[] { 0.2f, 0.4f, -0.1f, 0.3f }, new long[] { 4 }).Unwrap();
            using Tensor loopState = SynopCompute.AdaptiveDeltaStateUpdate(hIn, normed, gateLogits, baseAlpha).Unwrap();
            float[] loopVals = loopState.ToF32Array().Unwrap();
            Console.WriteLine(
                $"3. GDP(n_h=3) out[0..2]=[{gdpVals[0]:F4}, {gdpVals[1]:F4}] | AdaLN+AdaptiveDelta[0..4]=[{loopVals[0]:F4}, {loopVals[1]:F4}, {loopVals[2]:F4}, {loopVals[3]:F4}]"
            );

            // 4. NAVER DLoop Stage Confidence + Recurrent LastLoop KV Slots
            float[] dloopProbs = { 0.92f, 0.85f, 0.78f };
            float cSum = NnUtils.DLoopStageConfidence(dloopProbs, DLoopConfidenceMetric.SumLogProb).Unwrap();
            float cMean = NnUtils.DLoopStageConfidence(dloopProbs, DLoopConfidenceMetric.MeanLogProb).Unwrap();
            float cProd = NnUtils.DLoopStageConfidence(dloopProbs, DLoopConfidenceMetric.ProductProb).Unwrap();
            nuint slotsPer = ServeRuntime.RecurrentKvEffectiveSlots(RecurrentKvCacheMode.PerLoop, 4).Unwrap();
            nuint slotsLast = ServeRuntime.RecurrentKvEffectiveSlots(RecurrentKvCacheMode.LastLoop, 4).Unwrap();
            Console.WriteLine(
                $"4. NAVER DLoop conf(sum={cSum:F4}, mean={cMean:F4}, prod={cProd:F4}) | KV slots PerLoop={slotsPer} -> LastLoop={slotsLast}"
            );

            // 5. Calibrated Decision Scoring & System-2 Escalation Gate
            DecisionScoreResult scored = ServeRuntime.ScoreDecisionCandidates(
                new double[] { 0.3, 2.4, -0.5 }, temperature: 1.0
            ).Unwrap();
            EscalationResult gateFast = ServeRuntime.EvaluateEscalationGate(
                scored.Probabilities, minConfidence: 0.75, minMargin: 0.25, maxNormalizedEntropy: 0.60
            ).Unwrap();
            EscalationResult gateEsc = ServeRuntime.EvaluateEscalationGate(
                new double[] { 0.36, 0.34, 0.30 }, minConfidence: 0.75, minMargin: 0.25, maxNormalizedEntropy: 0.60
            ).Unwrap();
            Console.WriteLine(
                $"5. Calibrated Decision best={scored.Summary.BestIndex} conf={scored.Summary.Confidence:F4} | fastAccept={gateFast.FastAccepted}, ambiguousFastAccept={gateEsc.FastAccepted}"
            );

            // 6. Layer 6 RLCD Proper Scoring Loss + Elastic Depth Distillation (Ladder k <- k+1)
            CalibratedDecisionLossOutput rlcd = RlOps.CalibratedDecisionLoss(
                new double[] { 0.6, 1.4, -0.3 },
                targetClass: 1,
                rule: ProperScoringRule.Hybrid,
                refLogits: new double[] { 0.2, 0.5, 0.1 },
                klCoef: 0.1,
                temperature: 1.0
            ).Unwrap();
            DepthDistillationOutput dd = RlOps.DistillDepthStep(
                studentLogits: new double[] { 0.6, 1.1, -0.2, 0.1 },
                teacherLogits: new double[] { 0.4, 1.5, -0.3, 0.0 },
                studentDepth: 1,
                teacherDepth: 2,
                maxLoops: 4,
                anchorLogits: new double[] { 0.2, 2.0, -0.4, -0.1 },
                targetToken: 1,
                temperature: 1.25,
                mode: DepthDistillationMode.Ladder,
                divergence: DepthDistillationDivergence.ForwardKl,
                klWeight: 1.0,
                ceWeight: 0.25,
                anchorKlWeight: 0.05
            ).Unwrap();
            Console.WriteLine(
                $"6. RLCD loss={rlcd.Summary.TotalLoss:F5} (kl={rlcd.Summary.KlAnchor:F5}) | DepthDistill(1<-2) total={dd.Summary.TotalLoss:F5}, selfSpecAccept={dd.Summary.SelfSpecAcceptProb:F4}, top1Match={dd.Summary.TeacherStudentTop1Match}"
            );

            // 7. SynOP Central Hub Transpiler
            string ruleJson = SynopTranslationHub.TranslateSymbolThroughHubJson(
                "pytorch", "F.silu", "jax_flax_linen"
            ).Unwrap();
            Console.WriteLine($"7. Central Hub rewrite: {ruleJson}");
            return 0;
        }
    }
}
