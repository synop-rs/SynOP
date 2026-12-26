package synop

import (
	"errors"
	"math"
	"testing"
)

func mfPseudoVec(length int, seed uint64) []float32 {
	s := seed*6364136223846793005 + 1
	out := make([]float32, length)
	for i := 0; i < length; i++ {
		s = s*6364136223846793005 + 1442695040888963407
		u := float32(s>>33) / float32(uint64(1)<<31)
		out[i] = (u - 0.5) * 2.0
	}
	return out
}

// mfRefSDPA computes exact dense scaled dot-product attention in float64 for
// independent ground-truth verification of Radial, SVG2, and SageAttention.
// q: [B, H_q, N, D], k/v: [B, H_kv, N, D], H_q % H_kv == 0.
func mfRefSDPA(q, k, v []float32, b, hQ, hKV, n, d int, causal bool) []float32 {
	out := make([]float32, b*hQ*n*d)
	scale := 1.0 / math.Sqrt(float64(d))
	group := hQ / hKV
	scores := make([]float64, n)
	probs := make([]float64, n)

	for bi := 0; bi < b; bi++ {
		for hq := 0; hq < hQ; hq++ {
			hkv := hq / group
			qBase := (bi*hQ + hq) * n * d
			kvBase := (bi*hKV + hkv) * n * d
			for i := 0; i < n; i++ {
				maxScore := math.Inf(-1)
				jLimit := n
				if causal {
					jLimit = i + 1
				}
				for j := 0; j < jLimit; j++ {
					var dot float64
					for dd := 0; dd < d; dd++ {
						dot += float64(q[qBase+i*d+dd]) * float64(k[kvBase+j*d+dd])
					}
					sc := dot * scale
					scores[j] = sc
					if sc > maxScore {
						maxScore = sc
					}
				}
				var sumExp float64
				for j := 0; j < jLimit; j++ {
					e := math.Exp(scores[j] - maxScore)
					probs[j] = e
					sumExp += e
				}
				invSum := 1.0 / sumExp
				for dd := 0; dd < d; dd++ {
					var acc float64
					for j := 0; j < jLimit; j++ {
						acc += (probs[j] * invSum) * float64(v[kvBase+j*d+dd])
					}
					out[qBase+i*d+dd] = float32(acc)
				}
			}
		}
	}
	return out
}

func TestMultimodalFrontierPodStructSizes(t *testing.T) {
	got := multimodalFrontierCPodSizes()
	want := [8]struct {
		name string
		size uintptr
	}{
		{"SynopMeanFlowResult", 64},
		{"SynopShortcutScfmResult", 48},
		{"SynopGrpoGuardConfig", 40},
		{"SynopGrpoGuardResult", 32},
		{"SynopReinFlowConfig", 56},
		{"SynopReinFlowResult", 64},
		{"SynopFqlConfig", 40},
		{"SynopFqlResult", 64},
	}
	for i, w := range want {
		if got[i] != w.size {
			t.Fatalf("sizeof(C.%s) = %d, want %d", w.name, got[i], w.size)
		}
	}
}

func TestRadialSvg2AndSageAttention(t *testing.T) {
	const (
		b      = 1
		hQ     = 4
		hKV    = 2
		frames = 4
		sp     = 4
		n      = frames * sp
		d      = 8
	)

	qv := mfPseudoVec(b*hQ*n*d, 11)
	kv := mfPseudoVec(b*hKV*n*d, 22)
	vv := mfPseudoVec(b*hKV*n*d, 33)

	q, err := NewTensorFromFloat32(qv, []int64{b, hQ, n, d})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(q): %v", err)
	}
	defer q.Close()
	k, err := NewTensorFromFloat32(kv, []int64{b, hKV, n, d})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(k): %v", err)
	}
	defer k.Close()
	v, err := NewTensorFromFloat32(vv, []int64{b, hKV, n, d})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(v): %v", err)
	}
	defer v.Close()

	refDense := mfRefSDPA(qv, kv, vv, b, hQ, hKV, n, d, false)
	refCausal := mfRefSDPA(qv, kv, vv, b, hQ, hKV, n, d, true)

	// 1. RadialSpatiotemporalAttn: single-frame dense match + multi-frame causal sparse
	radDense, dens, err := RadialSpatiotemporalAttn(q, k, v, 1, n, n, false)
	if err != nil {
		t.Fatalf("RadialSpatiotemporalAttn(dense): %v", err)
	}
	defer radDense.Close()
	if !almostEqualF32(dens, 1.0, 1e-6) {
		t.Fatalf("Radial dense density = %v, want 1.0", dens)
	}
	radDenseVals, err := radDense.ToFloat32()
	if err != nil {
		t.Fatalf("radDense.ToFloat32: %v", err)
	}
	for i := range refDense {
		if !almostEqualF32(radDenseVals[i], refDense[i], 1e-5) {
			t.Fatalf("Radial dense[%d] = %v, want %v", i, radDenseVals[i], refDense[i])
		}
	}

	radSparse, densSp, err := RadialSpatiotemporalAttn(q, k, v, frames, sp, 2, true)
	if err != nil {
		t.Fatalf("RadialSpatiotemporalAttn(sparse causal): %v", err)
	}
	defer radSparse.Close()
	if !(densSp > 0.0 && densSp < 1.0) {
		t.Fatalf("Radial sparse causal density = %v, want in (0, 1)", densSp)
	}
	radSparseVals, err := radSparse.ToFloat32()
	if err != nil {
		t.Fatalf("radSparse.ToFloat32: %v", err)
	}
	for i, val := range radSparseVals {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			t.Fatalf("Radial sparse non-finite at %d: %v", i, val)
		}
	}

	// Error paths for RadialSpatiotemporalAttn
	if _, _, err := RadialSpatiotemporalAttn(nil, k, v, frames, sp, 2, false); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("Radial(nil q) err = %v, want ErrNullPointer", err)
	}
	if _, _, err := RadialSpatiotemporalAttn(q, k, v, -1, sp, 2, false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Radial(negative frames) err = %v, want ErrInvalidArg", err)
	}
	if _, _, err := RadialSpatiotemporalAttn(q, k, v, frames+1, sp, 2, false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Radial(frames*sp != N) err = %v, want ErrInvalidArg", err)
	}

	// 2. Svg2SemanticBlockSparseAttn: exact match when topK == numClusters, sparse when topK < numClusters
	svgDense, svgDens, err := Svg2SemanticBlockSparseAttn(q, k, v, 4, 4, 3, false)
	if err != nil {
		t.Fatalf("Svg2SemanticBlockSparseAttn(dense): %v", err)
	}
	defer svgDense.Close()
	if !almostEqualF32(svgDens, 1.0, 1e-6) {
		t.Fatalf("SVG2 dense density = %v, want 1.0", svgDens)
	}
	svgDenseVals, err := svgDense.ToFloat32()
	if err != nil {
		t.Fatalf("svgDense.ToFloat32: %v", err)
	}
	for i := range refDense {
		if !almostEqualF32(svgDenseVals[i], refDense[i], 1e-5) {
			t.Fatalf("SVG2 dense[%d] = %v, want %v", i, svgDenseVals[i], refDense[i])
		}
	}

	svgSparse, svgSpDens, err := Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 3, true)
	if err != nil {
		t.Fatalf("Svg2SemanticBlockSparseAttn(sparse causal): %v", err)
	}
	defer svgSparse.Close()
	if !(svgSpDens > 0.0 && svgSpDens < 1.0) {
		t.Fatalf("SVG2 sparse causal density = %v, want in (0, 1)", svgSpDens)
	}
	svgSpVals, err := svgSparse.ToFloat32()
	if err != nil {
		t.Fatalf("svgSparse.ToFloat32: %v", err)
	}
	for i, val := range svgSpVals {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			t.Fatalf("SVG2 sparse non-finite at %d: %v", i, val)
		}
	}
	if _, _, err := Svg2SemanticBlockSparseAttn(nil, k, v, 4, 2, 3, false); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("SVG2(nil q) err = %v, want ErrNullPointer", err)
	}
	if _, _, err := Svg2SemanticBlockSparseAttn(q, k, v, -1, 2, 3, false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SVG2(negative clusters) err = %v, want ErrInvalidArg", err)
	}

	// 3. SageSmoothQuantAttn: INT8 smooth-quant close to dense & causal SDPA
	sageOut, err := SageSmoothQuantAttn(q, k, v, 4, false)
	if err != nil {
		t.Fatalf("SageSmoothQuantAttn(non-causal): %v", err)
	}
	defer sageOut.Close()
	sageVals, err := sageOut.ToFloat32()
	if err != nil {
		t.Fatalf("sageOut.ToFloat32: %v", err)
	}
	var maxErr float64
	for i := range refDense {
		diff := math.Abs(float64(sageVals[i] - refDense[i]))
		if diff > maxErr {
			maxErr = diff
		}
	}
	if maxErr >= 0.05 {
		t.Fatalf("SageSmoothQuantAttn(non-causal) maxErr = %v, want < 0.05", maxErr)
	}

	sageCausal, err := SageSmoothQuantAttn(q, k, v, 4, true)
	if err != nil {
		t.Fatalf("SageSmoothQuantAttn(causal): %v", err)
	}
	defer sageCausal.Close()
	sageCausalVals, err := sageCausal.ToFloat32()
	if err != nil {
		t.Fatalf("sageCausal.ToFloat32: %v", err)
	}
	var maxCausalErr float64
	for i := range refCausal {
		diff := math.Abs(float64(sageCausalVals[i] - refCausal[i]))
		if diff > maxCausalErr {
			maxCausalErr = diff
		}
	}
	if maxCausalErr >= 0.05 {
		t.Fatalf("SageSmoothQuantAttn(causal) maxErr = %v, want < 0.05", maxCausalErr)
	}

	if _, err := SageSmoothQuantAttn(nil, k, v, 4, false); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("SageSmoothQuantAttn(nil q) err = %v, want ErrNullPointer", err)
	}
	if _, err := SageSmoothQuantAttn(q, k, v, -1, false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SageSmoothQuantAttn(negative blockSize) err = %v, want ErrInvalidArg", err)
	}
	if _, err := SageSmoothQuantAttn(q, k, v, 0, false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SageSmoothQuantAttn(blockSize=0) err = %v, want ErrInvalidArg", err)
	}
}

func TestTdtTransducerLossAndGreedyDecode(t *testing.T) {
	// 1. TdtTransducerForwardLoss: ragged batch B=2, T=4, U+1=3, V=4, D_dur=3
	tokData := make([]float32, 2*4*3*4)
	for i := range tokData {
		tokData[i] = 0.1
	}
	durData := make([]float32, 2*4*3*3)
	for i := range durData {
		durData[i] = 0.2
	}
	tokH, err := NewTensorFromFloat32(tokData, []int64{2, 4, 3, 4})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(tokH): %v", err)
	}
	defer tokH.Close()
	durH, err := NewTensorFromFloat32(durData, []int64{2, 4, 3, 3})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(durH): %v", err)
	}
	defer durH.Close()

	durs := []int{0, 1, 2}
	loss, err := TdtTransducerForwardLoss(
		tokH,
		durH,
		[][]uint32{{1, 2}, {3}},
		[]int{4, 3},
		durs,
		0,
	)
	if err != nil {
		t.Fatalf("TdtTransducerForwardLoss(ragged): %v", err)
	}
	if math.IsNaN(float64(loss)) || math.IsInf(float64(loss), 0) || loss <= 0 {
		t.Fatalf("TdtTransducerForwardLoss = %v, want finite > 0", loss)
	}

	// Empty-target utterances (tests targetsFlat == nil with targets_flat_len == 0 across cgo)
	emptyLoss, err := TdtTransducerForwardLoss(
		tokH,
		durH,
		[][]uint32{{}, {}},
		[]int{4, 3},
		durs,
		0,
	)
	if err != nil {
		t.Fatalf("TdtTransducerForwardLoss(empty targets): %v", err)
	}
	if math.IsNaN(float64(emptyLoss)) || math.IsInf(float64(emptyLoss), 0) || emptyLoss <= 0 {
		t.Fatalf("TdtTransducerForwardLoss(empty targets) = %v, want finite > 0", emptyLoss)
	}

	// Error paths for TdtTransducerForwardLoss
	if _, err := TdtTransducerForwardLoss(nil, durH, [][]uint32{{1}}, []int{4}, durs, 0); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("TdtTransducerForwardLoss(nil tok) err = %v, want ErrNullPointer", err)
	}
	if _, err := TdtTransducerForwardLoss(tokH, durH, nil, []int{}, durs, 0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("TdtTransducerForwardLoss(empty batch) err = %v, want ErrInvalidArg", err)
	}
	if _, err := TdtTransducerForwardLoss(tokH, durH, [][]uint32{{1}}, []int{4, 3}, durs, 0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("TdtTransducerForwardLoss(len mismatch) err = %v, want ErrInvalidArg", err)
	}
	if _, err := TdtTransducerForwardLoss(tokH, durH, [][]uint32{{1}, {2}}, []int{4, 3}, nil, 0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("TdtTransducerForwardLoss(empty durations) err = %v, want ErrInvalidArg", err)
	}

	// 2. TdtGreedyDecode: deterministic multi-frame skipping (4 frames -> 1 token, 2 skipped)
	decTok := make([]float32, 4*4)
	decDur := make([]float32, 4*3)
	for i := range decTok {
		decTok[i] = -10.0
	}
	for i := range decDur {
		decDur[i] = -10.0
	}
	decTok[0*4+2] = 10.0 // frame 0 emits token 2
	decDur[0*3+2] = 10.0 // dur=2 -> skips frame 1
	decTok[2*4+0] = 10.0 // frame 2 emits blank (0)
	decDur[2*3+2] = 10.0 // dur=2 -> skips frame 3

	decTokH, err := NewTensorFromFloat32(decTok, []int64{4, 4})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(decTokH): %v", err)
	}
	defer decTokH.Close()
	decDurH, err := NewTensorFromFloat32(decDur, []int64{4, 3})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(decDurH): %v", err)
	}
	defer decDurH.Close()

	decRes, err := TdtGreedyDecode(decTokH, decDurH, durs, 0, 4)
	if err != nil {
		t.Fatalf("TdtGreedyDecode: %v", err)
	}
	if len(decRes.Tokens) != 1 || decRes.Tokens[0] != 2 ||
		len(decRes.Timestamps) != 1 || decRes.Timestamps[0] != 0 ||
		decRes.FramesSkipped != 2 {
		t.Fatalf("unexpected TdtGreedyDecode result: %+v", decRes)
	}

	// All-blank utterance (0 emitted tokens)
	blankTok := make([]float32, 4*4)
	blankDur := make([]float32, 4*3)
	for f := 0; f < 4; f++ {
		blankTok[f*4+0] = 10.0 // blank
		blankDur[f*3+1] = 10.0 // dur=1
	}
	blankTokH, _ := NewTensorFromFloat32(blankTok, []int64{4, 4})
	defer blankTokH.Close()
	blankDurH, _ := NewTensorFromFloat32(blankDur, []int64{4, 3})
	defer blankDurH.Close()

	blankRes, err := TdtGreedyDecode(blankTokH, blankDurH, durs, 0, 4)
	if err != nil {
		t.Fatalf("TdtGreedyDecode(all blank): %v", err)
	}
	if len(blankRes.Tokens) != 0 || len(blankRes.Timestamps) != 0 {
		t.Fatalf("expected 0 emitted tokens for all-blank utterance, got %+v", blankRes)
	}

	// Long utterance (> 64 emitted tokens) exercising automatic buffer growth retry
	const longT = 72
	longTok := make([]float32, longT*4)
	longDur := make([]float32, longT*3)
	for i := range longTok {
		longTok[i] = -10.0
	}
	for i := range longDur {
		longDur[i] = -10.0
	}
	for f := 0; f < longT; f++ {
		longTok[f*4+1+(f%3)] = 10.0
		longDur[f*3+1] = 10.0 // dur=1
	}
	longTokH, _ := NewTensorFromFloat32(longTok, []int64{longT, 4})
	defer longTokH.Close()
	longDurH, _ := NewTensorFromFloat32(longDur, []int64{longT, 3})
	defer longDurH.Close()

	longRes, err := TdtGreedyDecode(longTokH, longDurH, durs, 0, 4)
	if err != nil {
		t.Fatalf("TdtGreedyDecode(long auto-resize): %v", err)
	}
	if len(longRes.Tokens) != longT || len(longRes.Timestamps) != longT || longRes.Timestamps[longT-1] != longT-1 {
		t.Fatalf("unexpected long TdtGreedyDecode: len(tokens)=%d len(timestamps)=%d", len(longRes.Tokens), len(longRes.Timestamps))
	}

	// Error paths for TdtGreedyDecode
	if _, err := TdtGreedyDecode(nil, decDurH, durs, 0, 4); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("TdtGreedyDecode(nil tok) err = %v, want ErrNullPointer", err)
	}
	if _, err := TdtGreedyDecode(decTokH, decDurH, nil, 0, 4); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("TdtGreedyDecode(empty durations) err = %v, want ErrInvalidArg", err)
	}
	if _, err := TdtGreedyDecode(decTokH, decDurH, durs, 0, -1); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("TdtGreedyDecode(negative maxSymbols) err = %v, want ErrInvalidArg", err)
	}
}

func TestFastDctActionCodecAndInt32Roundtrip(t *testing.T) {
	actData := mfPseudoVec(2*8*4, 77)
	actShape := []int64{2, 8, 4}
	actH, err := NewTensorFromFloat32(actData, actShape)
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(actH): %v", err)
	}
	defer actH.Close()

	// Encode with includeCoeffs=true
	toksI32, coeffsF32, err := FastDctActionEncode(actH, 100.0, true)
	if err != nil {
		t.Fatalf("FastDctActionEncode(includeCoeffs=true): %v", err)
	}
	defer toksI32.Close()
	defer coeffsF32.Close()
	if coeffsF32 == nil {
		t.Fatal("FastDctActionEncode(includeCoeffs=true) returned nil coeffsF32")
	}

	// Verify I32 readback matches round(coeff * scale) and roundtrips via NewTensorFromInt32
	tokVals, err := toksI32.ToInt32()
	if err != nil {
		t.Fatalf("toksI32.ToInt32: %v", err)
	}
	coeffVals, err := coeffsF32.ToFloat32()
	if err != nil {
		t.Fatalf("coeffsF32.ToFloat32: %v", err)
	}
	if len(tokVals) != len(actData) || len(coeffVals) != len(actData) {
		t.Fatalf("unexpected FAST DCT lengths: toks=%d coeffs=%d want=%d", len(tokVals), len(coeffVals), len(actData))
	}
	for i := range coeffVals {
		wantTok := int32(math.Round(float64(coeffVals[i]) * 100.0))
		if tokVals[i] != wantTok {
			t.Fatalf("tokVals[%d] = %d, want %d (coeff=%v)", i, tokVals[i], wantTok, coeffVals[i])
		}
	}

	toksRebuilt, err := NewTensorFromInt32(tokVals, actShape)
	if err != nil {
		t.Fatalf("NewTensorFromInt32: %v", err)
	}
	defer toksRebuilt.Close()

	// Exact decode from coeffsF32 & quantized decode from rebuilt I32 tokens
	recExactH, err := FastDctActionDecode(coeffsF32, 1.0)
	if err != nil {
		t.Fatalf("FastDctActionDecode(exact): %v", err)
	}
	defer recExactH.Close()
	recQuantH, err := FastDctActionDecode(toksRebuilt, 100.0)
	if err != nil {
		t.Fatalf("FastDctActionDecode(quantized): %v", err)
	}
	defer recQuantH.Close()

	recExact, _ := recExactH.ToFloat32()
	recQuant, _ := recQuantH.ToFloat32()
	for i := range actData {
		if !almostEqualF32(recExact[i], actData[i], 1e-5) {
			t.Fatalf("FAST DCT exact[%d] = %v, want %v", i, recExact[i], actData[i])
		}
		if !almostEqualF32(recQuant[i], actData[i], 0.02) {
			t.Fatalf("FAST DCT quant[%d] = %v, want %v", i, recQuant[i], actData[i])
		}
	}

	// Optional NULL output: includeCoeffs=false returns nil coeffsF32
	toksOnly, nilCoeffs, err := FastDctActionEncode(actH, 100.0, false)
	if err != nil {
		t.Fatalf("FastDctActionEncode(includeCoeffs=false): %v", err)
	}
	defer toksOnly.Close()
	if nilCoeffs != nil {
		t.Fatal("FastDctActionEncode(includeCoeffs=false) returned non-nil coeffsF32")
	}

	// Error paths
	if _, _, err := FastDctActionEncode(nil, 10.0, false); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("FastDctActionEncode(nil) err = %v, want ErrNullPointer", err)
	}
	if _, _, err := FastDctActionEncode(actH, float32(math.NaN()), false); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("FastDctActionEncode(NaN) err = %v, want ErrNonFinite", err)
	}
	if _, _, err := FastDctActionEncode(actH, 0.0, false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("FastDctActionEncode(scale=0) err = %v, want ErrInvalidArg", err)
	}
	if _, err := FastDctActionDecode(nil, 10.0); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("FastDctActionDecode(nil) err = %v, want ErrNullPointer", err)
	}
	if _, err := FastDctActionDecode(toksI32, -1.0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("FastDctActionDecode(scale<0) err = %v, want ErrInvalidArg", err)
	}
	if _, err := actH.ToInt32(); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("F32.ToInt32() err = %v, want ErrInvalidArg", err)
	}
}

func TestRtcBlendAndLatentCycleShift(t *testing.T) {
	// 1. RtcBlendPrefixInpaint: bit-exact prefix, strictly monotonic delay blend, bit-exact suffix
	const (
		horizon   = 6
		actionDim = 2
	)
	prev := make([]float32, horizon*actionDim)
	prop := make([]float32, horizon*actionDim)
	for i := range prev {
		prev[i] = 1.0 + float32(i)
		prop[i] = 100.0 + float32(i)
	}

	blended, err := RtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2, 2, 2.0)
	if err != nil {
		t.Fatalf("RtcBlendPrefixInpaint: %v", err)
	}
	for i := 0; i < 4; i++ {
		if math.Float32bits(blended[i]) != math.Float32bits(prev[i]) {
			t.Fatalf("RTC prefix[%d] = %v, want bit-exact %v", i, blended[i], prev[i])
		}
	}
	if !(blended[4] > prev[4] && blended[4] < prop[4]) || !(blended[6] > blended[4] && blended[6] < prop[6]) {
		t.Fatalf("RTC delay transition not monotonic: step2=%v step3=%v", blended[4], blended[6])
	}
	for i := 8; i < 12; i++ {
		if math.Float32bits(blended[i]) != math.Float32bits(prop[i]) {
			t.Fatalf("RTC suffix[%d] = %v, want bit-exact %v", i, blended[i], prop[i])
		}
	}

	// Error paths for RtcBlendPrefixInpaint
	if _, err := RtcBlendPrefixInpaint(nil, prop, horizon, actionDim, 2, 2, 2.0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("RTC(nil prev) err = %v, want ErrInvalidArg", err)
	}
	if _, err := RtcBlendPrefixInpaint(prev, prop, 0, actionDim, 2, 2, 2.0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("RTC(horizon=0) err = %v, want ErrInvalidArg", err)
	}
	if _, err := RtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2, 2, 0.0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("RTC(decay=0) err = %v, want ErrInvalidArg", err)
	}
	if _, err := RtcBlendPrefixInpaint(prev, prop, horizon, actionDim, 2, 2, float32(math.NaN())); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("RTC(NaN decay) err = %v, want ErrNonFinite", err)
	}
	nanPrev := append([]float32(nil), prev...)
	nanPrev[0] = float32(math.NaN())
	if _, err := RtcBlendPrefixInpaint(nanPrev, prop, horizon, actionDim, 2, 2, 2.0); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("RTC(NaN element) err = %v, want ErrNonFinite", err)
	}

	// 2. LatentCycleShiftFrames: bit-exact forward shift + inverse unshift roundtrip
	latData := make([]float32, 1*4*2*2)
	for i := range latData {
		latData[i] = float32(i)*0.5 - 3.25
	}
	latent, err := NewTensorFromFloat32(latData, []int64{1, 4, 2, 2})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(latent): %v", err)
	}
	defer latent.Close()

	shifted, err := LatentCycleShiftFrames(latent, 3, false)
	if err != nil {
		t.Fatalf("LatentCycleShiftFrames(shift): %v", err)
	}
	defer shifted.Close()
	unshifted, err := LatentCycleShiftFrames(shifted, 3, true)
	if err != nil {
		t.Fatalf("LatentCycleShiftFrames(unshift): %v", err)
	}
	defer unshifted.Close()

	shVals, _ := shifted.ToFloat32()
	unVals, _ := unshifted.ToFloat32()
	for i := 0; i < 4; i++ {
		if math.Float32bits(shVals[i]) != math.Float32bits(latData[3*4+i]) {
			t.Fatalf("shifted frame 0[%d] = %v, want %v", i, shVals[i], latData[3*4+i])
		}
	}
	for i := range latData {
		if math.Float32bits(unVals[i]) != math.Float32bits(latData[i]) {
			t.Fatalf("unshifted[%d] = %v, want bit-exact %v", i, unVals[i], latData[i])
		}
	}

	// Error paths for LatentCycleShiftFrames
	if _, err := LatentCycleShiftFrames(nil, 1, false); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("LatentCycleShiftFrames(nil) err = %v, want ErrNullPointer", err)
	}
	if _, err := LatentCycleShiftFrames(latent, -1, false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("LatentCycleShiftFrames(negative offset) err = %v, want ErrInvalidArg", err)
	}
	bad2D, _ := NewTensorFromFloat32(latData, []int64{4, 4})
	defer bad2D.Close()
	if _, err := LatentCycleShiftFrames(bad2D, 1, false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("LatentCycleShiftFrames(2D) err = %v, want ErrInvalidArg", err)
	}
}

func TestMeanFlowAndShortcutScfmSteps(t *testing.T) {
	// 1. MeanFlowStep: clipped + unclipped (nil) + central finite-difference gradient check
	uPred := []float64{0.6, -0.4, 1.1, 0.2}
	vT := []float64{1.0, -0.1, 0.8, 0.5}
	jvp := []float64{0.2, 0.3, -0.5, 0.1}
	clipNorm := 0.5

	mfRes, err := MeanFlowStep(uPred, vT, jvp, 0.25, 0.75, 1.0, 1e-2, &clipNorm)
	if err != nil {
		t.Fatalf("MeanFlowStep(clipped): %v", err)
	}
	if !almostEqualF64(mfRes.IntervalSpan, 0.5, 1e-12) || !(mfRes.Loss > 0 && mfRes.AdaptiveWeight > 0) {
		t.Fatalf("unexpected MeanFlowResult: %+v", mfRes)
	}

	const eps = 1e-6
	for k := range uPred {
		upP := append([]float64(nil), uPred...)
		upM := append([]float64(nil), uPred...)
		upP[k] += eps
		upM[k] -= eps
		rp, err := MeanFlowStep(upP, vT, jvp, 0.25, 0.75, 1.0, 1e-2, &clipNorm)
		if err != nil {
			t.Fatalf("MeanFlowStep(+eps): %v", err)
		}
		rm, err := MeanFlowStep(upM, vT, jvp, 0.25, 0.75, 1.0, 1e-2, &clipNorm)
		if err != nil {
			t.Fatalf("MeanFlowStep(-eps): %v", err)
		}
		fd := (rp.EffectivePotentialLoss - rm.EffectivePotentialLoss) / (2.0 * eps)
		if !almostEqualF64(mfRes.DUPred[k], fd, 1e-7) {
			t.Fatalf("MeanFlow DUPred[%d] = %.10f != fd = %.10f", k, mfRes.DUPred[k], fd)
		}
	}

	mfUnclipped, err := MeanFlowStep(uPred, vT, jvp, 0.25, 0.75, 1.0, 1e-2, nil)
	if err != nil {
		t.Fatalf("MeanFlowStep(nil clip): %v", err)
	}
	if math.IsNaN(mfUnclipped.Loss) || len(mfUnclipped.UTarget) != len(uPred) {
		t.Fatalf("unexpected unclipped MeanFlowResult: %+v", mfUnclipped)
	}

	// Error paths for MeanFlowStep
	if _, err := MeanFlowStep(nil, vT, jvp, 0.2, 0.8, 1.0, 1e-2, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("MeanFlowStep(empty) err = %v, want ErrInvalidArg", err)
	}
	if _, err := MeanFlowStep(uPred, vT[:2], jvp, 0.2, 0.8, 1.0, 1e-2, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("MeanFlowStep(mismatch) err = %v, want ErrInvalidArg", err)
	}
	if _, err := MeanFlowStep(uPred, vT, jvp, 0.9, 0.2, 1.0, 1e-2, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("MeanFlowStep(r>t) err = %v, want ErrInvalidArg", err)
	}

	// 2. ShortcutScfmStep: full (with FM anchor + cumulative target) & minimal (nil optional inputs)
	s2d := []float64{0.7, -0.3, 0.5}
	s1 := []float64{0.4, -0.2, 0.6}
	s2 := []float64{0.8, -0.6, 0.2}
	sBase := []float64{0.5, -0.1, 0.9}
	vTrue := []float64{0.3, 0.2, 0.4}
	sCum := []float64{0.65, -0.35, 0.45}

	scRes, err := ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, sBase, vTrue, sCum, 1.0, 0.25, 0.1)
	if err != nil {
		t.Fatalf("ShortcutScfmStep(full): %v", err)
	}
	for i := range s1 {
		if !almostEqualF64(scRes.STarget[i], 0.5*(s1[i]+s2[i]), 1e-12) {
			t.Fatalf("ShortcutScfm STarget[%d] = %v, want %v", i, scRes.STarget[i], 0.5*(s1[i]+s2[i]))
		}
	}
	for k := range s2d {
		p := append([]float64(nil), s2d...)
		m := append([]float64(nil), s2d...)
		p[k] += eps
		m[k] -= eps
		rp, err := ShortcutScfmStep(p, s1, s2, 0.25, 0.25, sBase, vTrue, sCum, 1.0, 0.25, 0.1)
		if err != nil {
			t.Fatalf("ShortcutScfm(+eps s2d): %v", err)
		}
		rm, err := ShortcutScfmStep(m, s1, s2, 0.25, 0.25, sBase, vTrue, sCum, 1.0, 0.25, 0.1)
		if err != nil {
			t.Fatalf("ShortcutScfm(-eps s2d): %v", err)
		}
		fd := (rp.TotalLoss - rm.TotalLoss) / (2.0 * eps)
		if !almostEqualF64(scRes.DS2D[k], fd, 1e-7) {
			t.Fatalf("ShortcutScfm DS2D[%d] = %.10f != fd = %.10f", k, scRes.DS2D[k], fd)
		}

		bp := append([]float64(nil), sBase...)
		bm := append([]float64(nil), sBase...)
		bp[k] += eps
		bm[k] -= eps
		rbp, _ := ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, bp, vTrue, sCum, 1.0, 0.25, 0.1)
		rbm, _ := ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, bm, vTrue, sCum, 1.0, 0.25, 0.1)
		fdBase := (rbp.TotalLoss - rbm.TotalLoss) / (2.0 * eps)
		if !almostEqualF64(scRes.DSBase[k], fdBase, 1e-7) {
			t.Fatalf("ShortcutScfm DSBase[%d] = %.10f != fd = %.10f", k, scRes.DSBase[k], fdBase)
		}
	}

	// Optional nil FM anchor & cumulative target -> DSBase == nil, FMLoss == 0, CumulativeLoss == 0
	scMin, err := ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, nil, nil, nil, 1.0, 0.25, 0.1)
	if err != nil {
		t.Fatalf("ShortcutScfmStep(nil optionals): %v", err)
	}
	if scMin.DSBase != nil || scMin.FMLoss != 0.0 || scMin.CumulativeLoss != 0.0 {
		t.Fatalf("unexpected minimal ShortcutScfmResult: %+v", scMin)
	}

	// Error paths for ShortcutScfmStep
	if _, err := ShortcutScfmStep(nil, s1, s2, 0.25, 0.25, nil, nil, nil, 1.0, 0.25, 0.1); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("ShortcutScfmStep(empty) err = %v, want ErrInvalidArg", err)
	}
	if _, err := ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, sBase, nil, nil, 1.0, 0.25, 0.1); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("ShortcutScfmStep(half FM anchor) err = %v, want ErrInvalidArg", err)
	}
}

func TestGrpoGuardAndNegativeWerReward(t *testing.T) {
	// 1. GrpoGuardRegulatedRatio: nil config (Rust defaults) == DefaultGrpoGuardConfig()
	noisy := []float64{-2.0, -0.5, 0.5, 2.0}
	defRes, err := GrpoGuardRegulatedRatio(noisy, nil)
	if err != nil {
		t.Fatalf("GrpoGuardRegulatedRatio(nil cfg): %v", err)
	}
	if !(defRes.NormalizationScale > 1.0) || len(defRes.RegulatedRatios) != len(noisy) {
		t.Fatalf("unexpected GrpoGuardResult: %+v", defRes)
	}
	for i, r := range defRes.RegulatedRatios {
		if r < 0.8-1e-12 || r > 1.28+1e-12 {
			t.Fatalf("RegulatedRatios[%d] = %v outside [0.8, 1.28]", i, r)
		}
	}

	explicitDef := DefaultGrpoGuardConfig()
	explicitRes, err := GrpoGuardRegulatedRatio(noisy, &explicitDef)
	if err != nil {
		t.Fatalf("GrpoGuardRegulatedRatio(DefaultGrpoGuardConfig): %v", err)
	}
	if !almostEqualF64(defRes.NormalizationScale, explicitRes.NormalizationScale, 1e-12) ||
		!almostEqualF64(defRes.ClipFraction, explicitRes.ClipFraction, 1e-12) {
		t.Fatalf("nil cfg (%+v) != DefaultGrpoGuardConfig (%+v)", defRes, explicitRes)
	}

	customCfg := GrpoGuardConfig{
		TargetStd:       0.1,
		VarianceEps:     1e-8,
		EpsLow:          0.15,
		EpsHigh:         0.20,
		CenterLogRatios: true,
		AlwaysNormalize: true,
	}
	customRes, err := GrpoGuardRegulatedRatio([]float64{1.0, 1.05, 1.10, 1.15}, &customCfg)
	if err != nil {
		t.Fatalf("GrpoGuardRegulatedRatio(custom): %v", err)
	}
	for i, r := range customRes.RegulatedRatios {
		if r < 0.85-1e-12 || r > 1.20+1e-12 {
			t.Fatalf("custom RegulatedRatios[%d] = %v outside [0.85, 1.20]", i, r)
		}
	}

	if _, err := GrpoGuardRegulatedRatio(nil, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("GrpoGuardRegulatedRatio(nil) err = %v, want ErrInvalidArg", err)
	}
	if _, err := GrpoGuardRegulatedRatio([]float64{0.1, math.NaN()}, nil); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("GrpoGuardRegulatedRatio(NaN) err = %v, want ErrNonFinite", err)
	}

	// 2. NegativeWerReward: exact, substitution, empty slices, UTF-8 words
	rewExact, err := NegativeWerReward([]string{"hello", "world"}, []string{"hello", "world"})
	if err != nil || !almostEqualF64(rewExact, 0.0, 1e-12) {
		t.Fatalf("NegativeWerReward(exact) = (%v, %v), want (0, nil)", rewExact, err)
	}
	rewSub, err := NegativeWerReward([]string{"hello", "world"}, []string{"hello", "rust"})
	if err != nil || !almostEqualF64(rewSub, -0.5, 1e-12) {
		t.Fatalf("NegativeWerReward(sub) = (%v, %v), want (-0.5, nil)", rewSub, err)
	}
	rewBothEmpty, err := NegativeWerReward(nil, nil)
	if err != nil || !almostEqualF64(rewBothEmpty, 0.0, 1e-12) {
		t.Fatalf("NegativeWerReward(nil, nil) = (%v, %v), want (0, nil)", rewBothEmpty, err)
	}
	rewEmptyRef, err := NegativeWerReward([]string{}, []string{"extra", "tokens"})
	if err != nil || !almostEqualF64(rewEmptyRef, -2.0, 1e-12) {
		t.Fatalf("NegativeWerReward(empty ref) = (%v, %v), want (-2.0, nil)", rewEmptyRef, err)
	}
	rewEmptyHyp, err := NegativeWerReward([]string{"hello", "world"}, []string{})
	if err != nil || !almostEqualF64(rewEmptyHyp, -1.0, 1e-12) {
		t.Fatalf("NegativeWerReward(empty hyp) = (%v, %v), want (-1.0, nil)", rewEmptyHyp, err)
	}
	rewUTF8, err := NegativeWerReward([]string{"안녕", "세상"}, []string{"안녕", "고"})
	if err != nil || !almostEqualF64(rewUTF8, -0.5, 1e-12) {
		t.Fatalf("NegativeWerReward(UTF-8) = (%v, %v), want (-0.5, nil)", rewUTF8, err)
	}
}

func TestReinFlowAndFqlSteps(t *testing.T) {
	// 1. ReinFlowStepLoss: explicit config + refLogProb + central finite-diff wrt mu & logSigma
	mu := []float64{0.1, -0.2, 0.3, 0.4}
	ls := []float64{-0.5, -0.3, -0.4, -0.2}
	act := []float64{0.2, -0.1, 0.25, 0.55}
	refLP := -2.3
	cfg := ReinFlowConfig{
		ClipLow:     0.2,
		ClipHigh:    0.2,
		EntropyCoef: 0.05,
		KLBeta:      0.1,
		MinLogSigma: -10.0,
		MaxLogSigma: 2.0,
		KLKind:      KLK3,
		UseDrGRPO:   false,
	}

	rfRes, err := ReinFlowStepLoss(mu, ls, act, 2, 2, -2.1, 0.8, &refLP, &cfg)
	if err != nil {
		t.Fatalf("ReinFlowStepLoss(explicit): %v", err)
	}
	if len(rfRes.PerStepLogProbs) != 2 ||
		!almostEqualF64(rfRes.PerStepLogProbs[0]+rfRes.PerStepLogProbs[1], rfRes.TotalLogProb, 1e-12) {
		t.Fatalf("PerStepLogProbs sum mismatch: %+v", rfRes)
	}

	const eps = 1e-6
	for idx := range mu {
		mp := append([]float64(nil), mu...)
		mm := append([]float64(nil), mu...)
		mp[idx] += eps
		mm[idx] -= eps
		rp, err := ReinFlowStepLoss(mp, ls, act, 2, 2, -2.1, 0.8, &refLP, &cfg)
		if err != nil {
			t.Fatalf("ReinFlowStepLoss(+eps mu): %v", err)
		}
		rm, err := ReinFlowStepLoss(mm, ls, act, 2, 2, -2.1, 0.8, &refLP, &cfg)
		if err != nil {
			t.Fatalf("ReinFlowStepLoss(-eps mu): %v", err)
		}
		fdMu := (rp.TotalLoss - rm.TotalLoss) / (2.0 * eps)
		if !almostEqualF64(rfRes.DMuFlat[idx], fdMu, 1e-6) {
			t.Fatalf("ReinFlow DMuFlat[%d] = %.10f != fd = %.10f", idx, rfRes.DMuFlat[idx], fdMu)
		}

		lp := append([]float64(nil), ls...)
		lm := append([]float64(nil), ls...)
		lp[idx] += eps
		lm[idx] -= eps
		rp, err = ReinFlowStepLoss(mu, lp, act, 2, 2, -2.1, 0.8, &refLP, &cfg)
		if err != nil {
			t.Fatalf("ReinFlowStepLoss(+eps ls): %v", err)
		}
		rm, err = ReinFlowStepLoss(mu, lm, act, 2, 2, -2.1, 0.8, &refLP, &cfg)
		if err != nil {
			t.Fatalf("ReinFlowStepLoss(-eps ls): %v", err)
		}
		fdLS := (rp.TotalLoss - rm.TotalLoss) / (2.0 * eps)
		if !almostEqualF64(rfRes.DLogSigmaFlat[idx], fdLS, 1e-6) {
			t.Fatalf("ReinFlow DLogSigmaFlat[%d] = %.10f != fd = %.10f", idx, rfRes.DLogSigmaFlat[idx], fdLS)
		}
	}

	// Optional nil refLogProb & nil config (uses Rust defaults) + parity with DefaultReinFlowConfig
	rfNil, err := ReinFlowStepLoss(mu, ls, act, 2, 2, -2.1, 0.8, nil, nil)
	if err != nil {
		t.Fatalf("ReinFlowStepLoss(nil ref & cfg): %v", err)
	}
	defRfCfg := DefaultReinFlowConfig()
	rfDef, err := ReinFlowStepLoss(mu, ls, act, 2, 2, -2.1, 0.8, nil, &defRfCfg)
	if err != nil {
		t.Fatalf("ReinFlowStepLoss(DefaultReinFlowConfig): %v", err)
	}
	if !almostEqualF64(rfNil.TotalLoss, rfDef.TotalLoss, 1e-12) || rfNil.KLLoss != 0.0 {
		t.Fatalf("nil vs DefaultReinFlowConfig mismatch: nil=%+v def=%+v", rfNil, rfDef)
	}

	// Error paths for ReinFlowStepLoss
	if _, err := ReinFlowStepLoss(mu, ls, act, 0, 2, -2.1, 0.8, nil, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("ReinFlowStepLoss(numSteps=0) err = %v, want ErrInvalidArg", err)
	}
	if _, err := ReinFlowStepLoss(mu[:2], ls, act, 2, 2, -2.1, 0.8, nil, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("ReinFlowStepLoss(len mismatch) err = %v, want ErrInvalidArg", err)
	}

	// 2. FqlStep: explicit config + exact analytical formulas + done=true + nil default config
	vPred := []float64{0.6, -0.2, 0.9}
	a0 := []float64{0.1, 0.2, -0.3}
	a1 := []float64{0.8, -0.1, 0.5}
	a1Step := []float64{0.5, 0.0, 0.4}
	aFlowSG := []float64{0.7, -0.1, 0.45}
	dQDa := []float64{0.3, -0.4, 0.2}
	fqlCfg := FqlConfig{
		Gamma:        0.99,
		AlphaDistill: 4.0,
		BCWeight:     1.0,
		CriticWeight: 0.5,
		ActorWeight:  1.2,
	}

	fqlRes, err := FqlStep(vPred, a0, a1, a1Step, aFlowSG, dQDa, 1.5, 1.0, false, 2.0, 1.8, &fqlCfg)
	if err != nil {
		t.Fatalf("FqlStep(explicit): %v", err)
	}
	wantTD := 1.0 + 0.99*2.0
	if !almostEqualF64(fqlRes.TDTarget, wantTD, 1e-12) {
		t.Fatalf("FqlStep TDTarget = %v, want %v", fqlRes.TDTarget, wantTD)
	}
	for i := range dQDa {
		wantDA := 1.2 * (-dQDa[i] + 4.0*(2.0/3.0)*(a1Step[i]-aFlowSG[i]))
		if !almostEqualF64(fqlRes.DA1Step[i], wantDA, 1e-12) {
			t.Fatalf("FqlStep DA1Step[%d] = %.12f, want %.12f", i, fqlRes.DA1Step[i], wantDA)
		}
		wantDV := 1.0 * (2.0 / 3.0) * (vPred[i] - (a1[i] - a0[i]))
		if !almostEqualF64(fqlRes.DVPred[i], wantDV, 1e-12) {
			t.Fatalf("FqlStep DVPred[%d] = %.12f, want %.12f", i, fqlRes.DVPred[i], wantDV)
		}
	}
	wantDQ := 0.5 * 2.0 * (1.5 - wantTD)
	if !almostEqualF64(fqlRes.DQPred, wantDQ, 1e-12) {
		t.Fatalf("FqlStep DQPred = %.12f, want %.12f", fqlRes.DQPred, wantDQ)
	}

	// Terminal transition (done=true -> bootstrap zeroed) + nil config parity
	fqlDone, err := FqlStep(vPred, a0, a1, a1Step, aFlowSG, dQDa, 1.5, 1.0, true, 2.0, 1.8, nil)
	if err != nil {
		t.Fatalf("FqlStep(done=true, nil cfg): %v", err)
	}
	if !almostEqualF64(fqlDone.TDTarget, 1.0, 1e-12) {
		t.Fatalf("FqlStep(done=true) TDTarget = %v, want 1.0", fqlDone.TDTarget)
	}
	defFqlCfg := DefaultFqlConfig()
	fqlDef, err := FqlStep(vPred, a0, a1, a1Step, aFlowSG, dQDa, 1.5, 1.0, true, 2.0, 1.8, &defFqlCfg)
	if err != nil {
		t.Fatalf("FqlStep(DefaultFqlConfig): %v", err)
	}
	if !almostEqualF64(fqlDone.TotalLoss, fqlDef.TotalLoss, 1e-12) {
		t.Fatalf("FqlStep nil cfg (%+v) != DefaultFqlConfig (%+v)", fqlDone, fqlDef)
	}

	// Error paths for FqlStep
	if _, err := FqlStep(nil, a0, a1, a1Step, aFlowSG, dQDa, 1.5, 1.0, false, 2.0, 1.8, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("FqlStep(empty) err = %v, want ErrInvalidArg", err)
	}
	if _, err := FqlStep(vPred, a0[:2], a1, a1Step, aFlowSG, dQDa, 1.5, 1.0, false, 2.0, 1.8, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("FqlStep(len mismatch) err = %v, want ErrInvalidArg", err)
	}
	if _, err := FqlStep(vPred, a0, a1, a1Step, aFlowSG, dQDa, math.NaN(), 1.0, false, 2.0, 1.8, &fqlCfg); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("FqlStep(NaN qPred) err = %v, want ErrNonFinite", err)
	}
}
