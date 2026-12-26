package main

import (
	"fmt"
	"log"

	"github.com/synop-rs/SynOP/go/synop"
)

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
}
