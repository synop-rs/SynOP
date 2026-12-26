package main

import (
	"fmt"
	"log"
	"math"

	"github.com/synop-rs/SynOP/go/synop"
)

func fillWave(length int, seed, bias, scale float64) []float32 {
	out := make([]float32, length)
	for i := range out {
		out[i] = float32(math.Sin(float64(i+1)*0.37+seed)*scale + bias)
	}
	return out
}

func main() {
	fmt.Printf("SynOP Go Binding Quickstart (version=%s, abi=0x%08x, coreOps=%d, backends=%d)\n",
		synop.Version(), synop.ABIVersion(), synop.CoreOpCount(), synop.TargetBackendsCount())

	// 1. Type-safe causal masked attention: Finite + MaskSafe -> SoftmaxMaskSafe -> Finite
	scores, err := synop.NewFiniteTensorFromFloat32(
		[]float32{0.5, 1.2, -0.3, 0.1, 0.8, 0.4, -0.2, 0.3, 1.5},
		[]int64{3, 3},
	)
	if err != nil {
		log.Fatalf("NewFiniteTensorFromFloat32: %v", err)
	}
	defer scores.Close()

	mask, err := synop.CausalMaskF32(3)
	if err != nil {
		log.Fatalf("CausalMaskF32: %v", err)
	}
	defer mask.Close()

	masked, err := synop.ApplyAdditiveMask(scores, mask)
	if err != nil {
		log.Fatalf("ApplyAdditiveMask: %v", err)
	}
	defer masked.Close()

	probs, err := masked.SoftmaxMaskSafe()
	if err != nil {
		log.Fatalf("SoftmaxMaskSafe: %v", err)
	}
	defer probs.Close()
	pVals, err := probs.ToFloat32()
	if err != nil {
		log.Fatalf("ToFloat32: %v", err)
	}
	fmt.Printf("1. Causal SoftmaxMaskSafe [3x3]: %v\n", pVals)

	// 2. Layer 1 FP8 E4M3 quantization + scaled linear
	wData := make([]float32, 2*32)
	xData := make([]float32, 1*32)
	for i := range wData {
		wData[i] = float32((i%11)-5) * 0.05
	}
	for i := range xData {
		xData[i] = float32((i%7)-3) * 0.1
	}
	w, err := synop.NewTensorFromFloat32(wData, []int64{2, 32})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(w): %v", err)
	}
	defer w.Close()
	x, err := synop.NewTensorFromFloat32(xData, []int64{1, 32})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(x): %v", err)
	}
	defer x.Close()

	wFp8, wScale, err := synop.QuantizeFp8E4M3(w, true)
	if err != nil {
		log.Fatalf("QuantizeFp8E4M3: %v", err)
	}
	defer wFp8.Close()
	defer wScale.Close()

	yFp8, err := synop.Fp8ScaledLinear(x, wFp8, wScale, false, nil)
	if err != nil {
		log.Fatalf("Fp8ScaledLinear: %v", err)
	}
	defer yFp8.Close()
	yVals, err := yFp8.ToFloat32()
	if err != nil {
		log.Fatalf("yFp8.ToFloat32: %v", err)
	}
	fmt.Printf("2. FP8 E4M3 ScaledLinear output: %v\n", yVals)

	// 3. Layer 5 Calibrated Decision Scoring & Escalation Gate
	decProbs, decSummary, err := synop.ScoreDecisionCandidates([]float64{0.3, 2.4, -0.5}, 1.0, nil)
	if err != nil {
		log.Fatalf("ScoreDecisionCandidates: %v", err)
	}
	gate, err := synop.EvaluateEscalationGate(decProbs, 0.75, 0.25, 0.60)
	if err != nil {
		log.Fatalf("EvaluateEscalationGate: %v", err)
	}
	fmt.Printf("3. Decision best=%d conf=%.4f fastAccept=%v\n", decSummary.BestIndex, decSummary.Confidence, gate.FastAccepted)

	// 4. Layer 6 RLCD Calibrated Decision Loss
	_, dLogits, rlcdRes, err := synop.CalibratedDecisionLoss(
		[]float64{0.6, 1.4, -0.3},
		[]float64{0.2, 0.5, 0.1},
		1,
		synop.ScoringHybrid,
		0.1,
		1.0,
	)
	if err != nil {
		log.Fatalf("CalibratedDecisionLoss: %v", err)
	}
	fmt.Printf("4. RLCD Hybrid loss=%.6f kl=%.6f dLogits=%v\n", rlcdRes.TotalLoss, rlcdRes.KLAnchor, dLogits)

	// 5. SynOP Central Hub Transpiler
	ruleJSON, err := synop.SymbolThroughHubJSON("pytorch", "F.silu", "jax_flax_linen")
	if err != nil {
		log.Fatalf("SymbolThroughHubJSON: %v", err)
	}
	fmt.Printf("5. Central Hub rewrite rule: %s\n", ruleJSON)

	// 6. Householder Gated DeltaProduct (n_h=3) + AdaLN-RMSNorm + Adaptive-Delta
	qT, err := synop.NewTensorFromFloat32(fillWave(1*3*2*4, 1.1, 0.0, 0.5), []int64{1, 3, 2, 4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(q): %v", err)
	}
	defer qT.Close()
	kT, err := synop.NewTensorFromFloat32(fillWave(1*3*3*2*4, 2.3, 0.0, 0.5), []int64{1, 3, 3, 2, 4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(k): %v", err)
	}
	defer kT.Close()
	vT, err := synop.NewTensorFromFloat32(fillWave(1*3*3*4*2, 3.7, 0.0, 0.5), []int64{1, 3, 3, 4, 2})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(v): %v", err)
	}
	defer vT.Close()
	aT, err := synop.NewTensorFromFloat32(fillWave(1*3*4, 4.9, -2.5, 0.25), []int64{1, 3, 4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(a): %v", err)
	}
	defer aT.Close()
	bT, err := synop.NewTensorFromFloat32(fillWave(1*3*3*4, 5.5, 1.0, 0.4), []int64{1, 3, 3, 4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(b): %v", err)
	}
	defer bT.Close()
	aLogT, err := synop.NewTensorFromFloat32([]float32{-2.0, -1.5, -2.2, -1.8}, []int64{4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(aLog): %v", err)
	}
	defer aLogT.Close()
	dtBiasT, err := synop.NewTensorFromFloat32([]float32{-0.8, -1.0, -0.5, -1.2}, []int64{4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(dtBias): %v", err)
	}
	defer dtBiasT.Close()
	gdpState, err := synop.Zeros([]int64{1, 4, 4, 2})
	if err != nil {
		log.Fatalf("Zeros(gdpState): %v", err)
	}
	defer gdpState.Close()

	gdpOut, err := synop.GatedDeltaProductRecurrence(qT, kT, vT, aT, bT, aLogT, dtBiasT, true, gdpState)
	if err != nil {
		log.Fatalf("GatedDeltaProductRecurrence: %v", err)
	}
	defer gdpOut.Close()
	gdpVals, err := gdpOut.ToFloat32()
	if err != nil {
		log.Fatalf("gdpOut.ToFloat32: %v", err)
	}

	hIn, err := synop.NewTensorFromFloat32([]float32{0.8, -0.4, 1.2, 0.3, -0.6, 0.9, 0.2, -1.1}, []int64{2, 4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(hIn): %v", err)
	}
	defer hIn.Close()
	normW, err := synop.NewTensorFromFloat32([]float32{1.0, 1.0, 1.0, 1.0}, []int64{4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(normW): %v", err)
	}
	defer normW.Close()
	scaleT, err := synop.NewTensorFromFloat32([]float32{0.15, -0.10, 0.20, 0.05}, []int64{4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(scaleT): %v", err)
	}
	defer scaleT.Close()
	shiftT, err := synop.NewTensorFromFloat32([]float32{0.02, -0.03, 0.01, 0.04}, []int64{4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(shiftT): %v", err)
	}
	defer shiftT.Close()
	normed, err := synop.AdalnRmsnorm(hIn, normW, scaleT, shiftT, 1e-6)
	if err != nil {
		log.Fatalf("AdalnRmsnorm: %v", err)
	}
	defer normed.Close()

	gateLogits, err := synop.NewTensorFromFloat32([]float32{0.6, -0.4}, []int64{2, 1})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(gateLogits): %v", err)
	}
	defer gateLogits.Close()
	baseAlpha, err := synop.NewTensorFromFloat32([]float32{0.2, 0.4, -0.1, 0.3}, []int64{4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(baseAlpha): %v", err)
	}
	defer baseAlpha.Close()
	loopState, err := synop.AdaptiveDeltaStateUpdate(hIn, normed, gateLogits, baseAlpha)
	if err != nil {
		log.Fatalf("AdaptiveDeltaStateUpdate: %v", err)
	}
	defer loopState.Close()
	loopVals, err := loopState.ToFloat32()
	if err != nil {
		log.Fatalf("loopState.ToFloat32: %v", err)
	}
	fmt.Printf("6. GDP(n_h=3) out[0..2]=[%.4f, %.4f] | AdaLN+AdaptiveDelta[0..4]=[%.4f, %.4f, %.4f, %.4f]\n",
		gdpVals[0], gdpVals[1], loopVals[0], loopVals[1], loopVals[2], loopVals[3])

	// 7. NAVER DLoop Stage Confidence + Recurrent LastLoop KV Slots (4 -> 1)
	dloopProbs := []float32{0.92, 0.85, 0.78}
	cSum, err := synop.DLoopStageConfidence(dloopProbs, synop.DLoopSumLogProb)
	if err != nil {
		log.Fatalf("DLoopStageConfidence(SumLogProb): %v", err)
	}
	cMean, err := synop.DLoopStageConfidence(dloopProbs, synop.DLoopMeanLogProb)
	if err != nil {
		log.Fatalf("DLoopStageConfidence(MeanLogProb): %v", err)
	}
	cProd, err := synop.DLoopStageConfidence(dloopProbs, synop.DLoopProductProb)
	if err != nil {
		log.Fatalf("DLoopStageConfidence(ProductProb): %v", err)
	}
	slotsPer, err := synop.RecurrentKvEffectiveSlots(synop.RecurrentKvPerLoop, 4)
	if err != nil {
		log.Fatalf("RecurrentKvEffectiveSlots(PerLoop): %v", err)
	}
	slotsLast, err := synop.RecurrentKvEffectiveSlots(synop.RecurrentKvLastLoop, 4)
	if err != nil {
		log.Fatalf("RecurrentKvEffectiveSlots(LastLoop): %v", err)
	}
	fmt.Printf("7. NAVER DLoop conf(sum=%.4f, mean=%.4f, prod=%.4f) | KV slots PerLoop=%d -> LastLoop=%d\n",
		cSum, cMean, cProd, slotsPer, slotsLast)

	// 8. Elastic Depth Distillation (Ladder k <- k+1) + Self-Speculative Acceptance Probability
	ddGrads, ddRes, err := synop.DepthDistillationStep(
		[]float64{0.6, 1.1, -0.2, 0.1},
		[]float64{0.4, 1.5, -0.3, 0.0},
		[]float64{0.2, 2.0, -0.4, -0.1},
		1,
		1,
		2,
		4,
		1.25,
		synop.DepthDistillLadder,
		synop.DepthDistillForwardKL,
		1.0,
		0.25,
		0.05,
	)
	if err != nil {
		log.Fatalf("DepthDistillationStep: %v", err)
	}
	fmt.Printf("8. DepthDistillation(Ladder %d<-%d): totalLoss=%.5f kl=%.5f selfSpecAccept=%.4f top1Match=%v grad0=%.5f\n",
		ddRes.StudentDepth, ddRes.TeacherDepth, ddRes.TotalLoss, ddRes.KLLoss, ddRes.SelfSpecAcceptProb, ddRes.TeacherStudentTop1Match, ddGrads[0])

	// 9. Multimodal Frontier & Physical AI Primitives (Radial, FAST DCT, RTC, MeanFlow, GRPO-Guard, -WER, FQL)
	mfQ, err := synop.NewTensorFromFloat32(fillWave(1*2*8*4, 1.0, 0.0, 0.5), []int64{1, 2, 8, 4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(mfQ): %v", err)
	}
	defer mfQ.Close()
	mfK, err := synop.NewTensorFromFloat32(fillWave(1*2*8*4, 2.0, 0.0, 0.5), []int64{1, 2, 8, 4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(mfK): %v", err)
	}
	defer mfK.Close()
	mfV, err := synop.NewTensorFromFloat32(fillWave(1*2*8*4, 3.0, 0.0, 0.5), []int64{1, 2, 8, 4})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(mfV): %v", err)
	}
	defer mfV.Close()
	radOut, radDensity, err := synop.RadialSpatiotemporalAttn(mfQ, mfK, mfV, 2, 4, 2, true)
	if err != nil {
		log.Fatalf("RadialSpatiotemporalAttn: %v", err)
	}
	defer radOut.Close()

	actChunk, err := synop.NewTensorFromFloat32(fillWave(1*4*2, 4.0, 0.0, 0.8), []int64{1, 4, 2})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(actChunk): %v", err)
	}
	defer actChunk.Close()
	dctTokens, _, err := synop.FastDctActionEncode(actChunk, 50.0, false)
	if err != nil {
		log.Fatalf("FastDctActionEncode: %v", err)
	}
	defer dctTokens.Close()
	dctRec, err := synop.FastDctActionDecode(dctTokens, 50.0)
	if err != nil {
		log.Fatalf("FastDctActionDecode: %v", err)
	}
	defer dctRec.Close()

	rtcBlended, err := synop.RtcBlendPrefixInpaint(
		[]float32{1, 1, 2, 2, 3, 3, 4, 4},
		[]float32{10, 10, 20, 20, 30, 30, 40, 40},
		4, 2, 1, 2, 2.0,
	)
	if err != nil {
		log.Fatalf("RtcBlendPrefixInpaint: %v", err)
	}
	mfRes, err := synop.MeanFlowStep(
		[]float64{0.6, -0.4, 1.1},
		[]float64{1.0, -0.1, 0.8},
		[]float64{0.2, 0.3, -0.5},
		0.25, 0.75, 1.0, 1e-2, nil,
	)
	if err != nil {
		log.Fatalf("MeanFlowStep: %v", err)
	}
	guardRes, err := synop.GrpoGuardRegulatedRatio([]float64{-2.0, -0.5, 0.5, 2.0}, nil)
	if err != nil {
		log.Fatalf("GrpoGuardRegulatedRatio: %v", err)
	}
	werReward, err := synop.NegativeWerReward([]string{"hello", "synop"}, []string{"hello", "world"})
	if err != nil {
		log.Fatalf("NegativeWerReward: %v", err)
	}
	fqlRes, err := synop.FqlStep(
		[]float64{0.6, -0.2},
		[]float64{0.1, 0.2},
		[]float64{0.8, -0.1},
		[]float64{0.5, 0.0},
		[]float64{0.7, -0.1},
		[]float64{0.3, -0.4},
		1.5, 1.0, false, 2.0, 1.8, nil,
	)
	if err != nil {
		log.Fatalf("FqlStep: %v", err)
	}
	fmt.Printf("9. Multimodal Frontier: radialDensity=%.3f rtcMid=%.2f meanFlowLoss=%.4f guardScale=%.3f negWER=%.2f fqlTotal=%.4f\n",
		radDensity, rtcBlended[2], mfRes.Loss, guardRes.NormalizationScale, werReward, fqlRes.TotalLoss)

	// 10. CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290)
	swzOnce, err := synop.CuteSwizzleOffset(3, 3, 3, 64)
	if err != nil {
		log.Fatalf("CuteSwizzleOffset(forward): %v", err)
	}
	swzBack, err := synop.CuteSwizzleOffset(3, 3, 3, swzOnce)
	if err != nil {
		log.Fatalf("CuteSwizzleOffset(inverse): %v", err)
	}

	scA, err := synop.NewTensorFromFloat32(fillWave(8*8, 1.5, 0.0, 0.5), []int64{8, 8})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(scA): %v", err)
	}
	defer scA.Close()
	scB, err := synop.NewTensorFromFloat32(fillWave(8*8, 2.5, 0.0, 0.5), []int64{8, 8})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(scB): %v", err)
	}
	defer scB.Close()
	scBias, err := synop.NewTensorFromFloat32(fillWave(8, 3.5, 0.0, 0.2), []int64{8})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(scBias): %v", err)
	}
	defer scBias.Close()
	scRes, err := synop.NewTensorFromFloat32(fillWave(8*8, 4.5, 0.0, 0.3), []int64{8, 8})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(scRes): %v", err)
	}
	defer scRes.Close()

	evtT, err := synop.EvtMatmul(scA, scB, false, scBias, scRes, 0.75, 1.25, synop.EvtActSilu, false)
	if err != nil {
		log.Fatalf("EvtMatmul: %v", err)
	}
	defer evtT.Close()
	evtVals, err := evtT.ToFloat32()
	if err != nil {
		log.Fatalf("evtT.ToFloat32: %v", err)
	}

	planCfg := synop.DefaultSubCubicConfig()
	planCfg.PrecisionMode = synop.SubCubicPrecisionFp8E4m3Bf16Out
	planCfg.EnablePermutation = true
	scPlan, err := synop.SubCubicSelectPlan(2048, 2048, 2048, &planCfg)
	if err != nil {
		log.Fatalf("SubCubicSelectPlan: %v", err)
	}

	sw1Cfg := synop.DefaultSubCubicConfig()
	sw1Cfg.RecursionMode = synop.SubCubicRecursionSw1
	sw1Cfg.CubicCutoffMinDim = 2
	sw1Cfg.EnablePermutation = true
	scMM, err := synop.SubCubicMatmul(scA, scB, &sw1Cfg)
	if err != nil {
		log.Fatalf("SubCubicMatmul: %v", err)
	}
	defer scMM.Close()
	scMMVals, err := scMM.ToFloat32()
	if err != nil {
		log.Fatalf("scMM.ToFloat32: %v", err)
	}

	scWUp, err := synop.NewTensorFromFloat32(fillWave(8*6, 5.5, 0.0, 0.5), []int64{8, 6})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(scWUp): %v", err)
	}
	defer scWUp.Close()
	scWGate, err := synop.NewTensorFromFloat32(fillWave(8*6, 6.5, 0.0, 0.5), []int64{8, 6})
	if err != nil {
		log.Fatalf("NewTensorFromFloat32(scWGate): %v", err)
	}
	defer scWGate.Close()
	scSwiglu, err := synop.SubCubicMatmulSwigluFused(scA, scWUp, scWGate, &sw1Cfg)
	if err != nil {
		log.Fatalf("SubCubicMatmulSwigluFused: %v", err)
	}
	defer scSwiglu.Close()
	scSwigluVals, err := scSwiglu.ToFloat32()
	if err != nil {
		log.Fatalf("scSwiglu.ToFloat32: %v", err)
	}

	evictOrder, err := synop.SubCubicDyadicEvictionOrder(8)
	if err != nil {
		log.Fatalf("SubCubicDyadicEvictionOrder: %v", err)
	}
	fmt.Printf("10. CuTe/EVT/SubCubic-LLM: swz(64)=%d->%d evt0=%.4f plan(SW%d,subGEMMs=%d,ratio=%.4f,bf16Out=%v) scMM0=%.4f swiglu0=%.4f dyadic8=%v\n",
		swzOnce, swzBack, evtVals[0], scPlan.RecursionMode, scPlan.SubGemmCount, scPlan.TheoreticalFlopRatio,
		scPlan.PreservesBf16Output, scMMVals[0], scSwigluVals[0], evictOrder)
}
