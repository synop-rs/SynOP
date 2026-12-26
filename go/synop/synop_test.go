package synop

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func almostEqualF32(a, b, tol float32) bool {
	return float32(math.Abs(float64(a-b))) <= tol
}

func almostEqualF64(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func cosineSimF32(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		va := float64(a[i])
		vb := float64(b[i])
		dot += va * vb
		na += va * va
		nb += vb * vb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestMetadataAndABI(t *testing.T) {
	if v := Version(); v == "" {
		t.Fatal("Version() returned empty string")
	}
	if abi := ABIVersion(); abi == 0 {
		t.Fatal("ABIVersion() returned 0")
	}
	if ops := CoreOpCount(); ops == 0 {
		t.Fatal("CoreOpCount() returned 0")
	}
	cnt := TargetBackendsCount()
	if cnt <= 0 {
		t.Fatalf("TargetBackendsCount() = %d, want > 0", cnt)
	}
	backends, err := TargetBackends()
	if err != nil {
		t.Fatalf("TargetBackends() failed: %v", err)
	}
	if len(backends) != cnt {
		t.Fatalf("len(TargetBackends()) = %d, want %d", len(backends), cnt)
	}
	for i, name := range backends {
		if name == "" {
			t.Fatalf("TargetBackends()[%d] is empty", i)
		}
	}
	if _, err := TargetBackendAt(cnt + 100); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("TargetBackendAt out-of-range err = %v, want ErrInvalidArg", err)
	}
	ClearLastError()
	if code := LastErrorCode(); code != StatusOK {
		t.Fatalf("LastErrorCode() after ClearLastError() = %v, want StatusOK", code)
	}
}

func TestTensorLifecycleAndCoreOps(t *testing.T) {
	a, err := NewTensorFromFloat32([]float32{1, 2, 3, 4}, []int64{2, 2})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(a): %v", err)
	}
	defer a.Close()

	b, err := NewTensorFromFloat32([]float32{5, 6, 7, 8}, []int64{2, 2})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(b): %v", err)
	}
	defer b.Close()

	if rank, err := a.Rank(); err != nil || rank != 2 {
		t.Fatalf("Rank() = (%d, %v), want (2, nil)", rank, err)
	}
	if numel, err := a.Numel(); err != nil || numel != 4 {
		t.Fatalf("Numel() = (%d, %v), want (4, nil)", numel, err)
	}
	shape, err := a.Shape()
	if err != nil || len(shape) != 2 || shape[0] != 2 || shape[1] != 2 {
		t.Fatalf("Shape() = (%v, %v), want ([2 2], nil)", shape, err)
	}
	if tag, err := a.DTypeTag(); err != nil || tag == 0 {
		t.Fatalf("DTypeTag() = (%d, %v), want non-zero tag", tag, err)
	}

	// Zeros & Ones
	z, err := Zeros([]int64{2, 3})
	if err != nil {
		t.Fatalf("Zeros: %v", err)
	}
	defer z.Close()
	zv, err := z.ToFloat32()
	if err != nil || len(zv) != 6 {
		t.Fatalf("Zeros ToFloat32 = (%v, %v)", zv, err)
	}
	for i, v := range zv {
		if v != 0 {
			t.Fatalf("Zeros[%d] = %v, want 0", i, v)
		}
	}

	o, err := Ones([]int64{2, 3})
	if err != nil {
		t.Fatalf("Ones: %v", err)
	}
	defer o.Close()
	ov, err := o.ToFloat32()
	if err != nil || len(ov) != 6 {
		t.Fatalf("Ones ToFloat32 = (%v, %v)", ov, err)
	}
	for i, v := range ov {
		if v != 1 {
			t.Fatalf("Ones[%d] = %v, want 1", i, v)
		}
	}

	// Float64 & Int64 roundtrip
	tf64, err := NewTensorFromFloat64([]float64{1.25, -2.5}, []int64{2})
	if err != nil {
		t.Fatalf("NewTensorFromFloat64: %v", err)
	}
	defer tf64.Close()
	vf64, err := tf64.ToFloat64()
	if err != nil || len(vf64) != 2 || vf64[0] != 1.25 || vf64[1] != -2.5 {
		t.Fatalf("ToFloat64 = (%v, %v)", vf64, err)
	}

	ti64, err := NewTensorFromInt64([]int64{7, -9, 42}, []int64{3})
	if err != nil {
		t.Fatalf("NewTensorFromInt64: %v", err)
	}
	defer ti64.Close()
	vi64, err := ti64.ToInt64()
	if err != nil || len(vi64) != 3 || vi64[0] != 7 || vi64[1] != -9 || vi64[2] != 42 {
		t.Fatalf("ToInt64 = (%v, %v)", vi64, err)
	}

	// Add / Sub / Mul / Matmul / Softmax
	addT, err := a.Add(b)
	if err != nil {
		t.Fatalf("Add: %v", err)
	}
	defer addT.Close()
	addV, _ := addT.ToFloat32()
	wantAdd := []float32{6, 8, 10, 12}
	for i := range wantAdd {
		if !almostEqualF32(addV[i], wantAdd[i], 1e-5) {
			t.Fatalf("Add[%d] = %v, want %v", i, addV[i], wantAdd[i])
		}
	}

	subT, err := a.Sub(b)
	if err != nil {
		t.Fatalf("Sub: %v", err)
	}
	defer subT.Close()
	subV, _ := subT.ToFloat32()
	for i, v := range subV {
		if !almostEqualF32(v, -4, 1e-5) {
			t.Fatalf("Sub[%d] = %v, want -4", i, v)
		}
	}

	mulT, err := a.Mul(b)
	if err != nil {
		t.Fatalf("Mul: %v", err)
	}
	defer mulT.Close()
	mulV, _ := mulT.ToFloat32()
	wantMul := []float32{5, 12, 21, 32}
	for i := range wantMul {
		if !almostEqualF32(mulV[i], wantMul[i], 1e-5) {
			t.Fatalf("Mul[%d] = %v, want %v", i, mulV[i], wantMul[i])
		}
	}

	mmT, err := a.Matmul(b, false)
	if err != nil {
		t.Fatalf("Matmul(false): %v", err)
	}
	defer mmT.Close()
	mmV, _ := mmT.ToFloat32()
	wantMM := []float32{19, 22, 43, 50}
	for i := range wantMM {
		if !almostEqualF32(mmV[i], wantMM[i], 1e-4) {
			t.Fatalf("Matmul(false)[%d] = %v, want %v", i, mmV[i], wantMM[i])
		}
	}

	mmTransT, err := a.Matmul(b, true)
	if err != nil {
		t.Fatalf("Matmul(true): %v", err)
	}
	defer mmTransT.Close()
	mmTransV, _ := mmTransT.ToFloat32()
	wantMMT := []float32{17, 23, 39, 53}
	for i := range wantMMT {
		if !almostEqualF32(mmTransV[i], wantMMT[i], 1e-4) {
			t.Fatalf("Matmul(true)[%d] = %v, want %v", i, mmTransV[i], wantMMT[i])
		}
	}

	smIn, err := NewTensorFromFloat32([]float32{0, 0}, []int64{1, 2})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(smIn): %v", err)
	}
	defer smIn.Close()
	smOut, err := smIn.Softmax()
	if err != nil {
		t.Fatalf("Softmax: %v", err)
	}
	defer smOut.Close()
	smV, _ := smOut.ToFloat32()
	for i, v := range smV {
		if !almostEqualF32(v, 0.5, 1e-5) {
			t.Fatalf("Softmax[%d] = %v, want 0.5", i, v)
		}
	}

	// Clone and double-Close idempotency
	cl, err := a.Clone()
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}
	if err := cl.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := cl.Close(); err != nil {
		t.Fatalf("second Close (idempotency): %v", err)
	}
	if _, err := cl.Numel(); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("Numel on closed tensor err = %v, want ErrNullPointer", err)
	}
}

func TestSafetyTypesAndNumericStatus(t *testing.T) {
	nan := float32(math.NaN())
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))

	// FiniteTensor rejects NaN, +Inf, -Inf
	if _, err := NewFiniteTensorFromFloat32([]float32{1, nan}, []int64{2}); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("FiniteTensor NaN err = %v, want ErrNonFinite", err)
	}
	if _, err := NewFiniteTensorFromFloat32([]float32{1, posInf}, []int64{2}); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("FiniteTensor +Inf err = %v, want ErrNonFinite", err)
	}
	if _, err := NewFiniteTensorFromFloat32([]float32{1, negInf}, []int64{2}); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("FiniteTensor -Inf err = %v, want ErrNonFinite", err)
	}

	// VerifyFinite on unverified Tensor
	rawGood, err := NewTensorFromFloat32([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9}, []int64{3, 3})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32: %v", err)
	}
	defer rawGood.Close()
	fin, err := VerifyFinite(rawGood)
	if err != nil {
		t.Fatalf("VerifyFinite(rawGood): %v", err)
	}
	defer fin.Close()

	fin2, err := NewFiniteTensorFromFloat32([]float32{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, []int64{3, 3})
	if err != nil {
		t.Fatalf("NewFiniteTensorFromFloat32: %v", err)
	}
	defer fin2.Close()

	finSum, err := fin.AddFinite(fin2)
	if err != nil {
		t.Fatalf("AddFinite: %v", err)
	}
	defer finSum.Close()
	sumVals, err := finSum.ToFloat32()
	if err != nil || len(sumVals) != 9 || !almostEqualF32(sumVals[0], 1.5, 1e-5) {
		t.Fatalf("AddFinite values = (%v, %v)", sumVals, err)
	}

	rawBad, err := NewTensorFromFloat32([]float32{1, negInf}, []int64{2})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(rawBad): %v", err)
	}
	defer rawBad.Close()
	if _, err := VerifyFinite(rawBad); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("VerifyFinite(rawBad) err = %v, want ErrNonFinite", err)
	}

	// MaskSafeTensor permits -Inf, rejects NaN/+Inf
	msFromRaw, err := VerifyMaskSafe(rawBad)
	if err != nil {
		t.Fatalf("VerifyMaskSafe(rawBad): %v", err)
	}
	defer msFromRaw.Close()
	if _, err := NewMaskSafeTensorFromFloat32([]float32{0, posInf}, []int64{2}); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("MaskSafeTensor +Inf err = %v, want ErrNonFinite", err)
	}

	// CausalMaskF32 -> ApplyAdditiveMask -> SoftmaxMaskSafe / LogSoftmaxMaskSafe
	mask, err := CausalMaskF32(3)
	if err != nil {
		t.Fatalf("CausalMaskF32(3): %v", err)
	}
	defer mask.Close()

	masked, err := ApplyAdditiveMask(fin, mask)
	if err != nil {
		t.Fatalf("ApplyAdditiveMask: %v", err)
	}
	defer masked.Close()

	probs, err := masked.SoftmaxMaskSafe()
	if err != nil {
		t.Fatalf("SoftmaxMaskSafe: %v", err)
	}
	defer probs.Close()
	pVals, err := probs.ToFloat32()
	if err != nil || len(pVals) != 9 {
		t.Fatalf("SoftmaxMaskSafe ToFloat32 = (%v, %v)", pVals, err)
	}
	// Row 0: [1, 0, 0]; Row 1: upper entry [1,2] == 0
	if !almostEqualF32(pVals[0], 1.0, 1e-5) || pVals[1] != 0 || pVals[2] != 0 || pVals[5] != 0 {
		t.Fatalf("unexpected causal softmax probabilities: %v", pVals)
	}
	for row := 0; row < 3; row++ {
		rowSum := pVals[row*3] + pVals[row*3+1] + pVals[row*3+2]
		if !almostEqualF32(rowSum, 1.0, 1e-5) {
			t.Fatalf("row %d sum = %v, want 1.0", row, rowSum)
		}
	}

	logProbs, err := masked.LogSoftmaxMaskSafe()
	if err != nil {
		t.Fatalf("LogSoftmaxMaskSafe: %v", err)
	}
	defer logProbs.Close()
	lpVals, err := logProbs.ToFloat32()
	if err != nil || len(lpVals) != 9 {
		t.Fatalf("LogSoftmaxMaskSafe ToFloat32 = (%v, %v)", lpVals, err)
	}
	if !math.IsInf(float64(lpVals[1]), -1) || !math.IsInf(float64(lpVals[2]), -1) || !math.IsInf(float64(lpVals[5]), -1) {
		t.Fatalf("expected -Inf in masked upper triangle of LogSoftmaxMaskSafe: %v", lpVals)
	}
	if !almostEqualF32(lpVals[0], 0.0, 1e-5) {
		t.Fatalf("lpVals[0] = %v, want 0.0", lpVals[0])
	}

	// Domain scalars & slice validators
	if err := ValidateFloat32Slice([]float32{1, 2, 3}); err != nil {
		t.Fatalf("ValidateFloat32Slice(good): %v", err)
	}
	if err := ValidateFloat32Slice([]float32{1, nan}); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("ValidateFloat32Slice(NaN) = %v, want ErrNonFinite", err)
	}
	if err := ValidateFloat64Slice([]float64{1, 2}); err != nil {
		t.Fatalf("ValidateFloat64Slice(good): %v", err)
	}
	if v, err := ValidateFiniteF32(3.5); err != nil || v != 3.5 {
		t.Fatalf("ValidateFiniteF32(3.5) = (%v, %v)", v, err)
	}
	if _, err := ValidateFiniteF32(nan); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("ValidateFiniteF32(NaN) = %v, want ErrNonFinite", err)
	}
	if v, err := ValidateFiniteF64(-2.25); err != nil || v != -2.25 {
		t.Fatalf("ValidateFiniteF64(-2.25) = (%v, %v)", v, err)
	}
	if v, err := ValidatePositiveF32(0.5); err != nil || v != 0.5 {
		t.Fatalf("ValidatePositiveF32(0.5) = (%v, %v)", v, err)
	}
	if _, err := ValidatePositiveF32(0.0); !errors.Is(err, ErrOutOfDomain) {
		t.Fatalf("ValidatePositiveF32(0) = %v, want ErrOutOfDomain", err)
	}
	if v, err := ValidateNonNegativeF32(0.0); err != nil || v != 0.0 {
		t.Fatalf("ValidateNonNegativeF32(0) = (%v, %v)", v, err)
	}
	if _, err := ValidateNonNegativeF32(-1e-3); !errors.Is(err, ErrOutOfDomain) {
		t.Fatalf("ValidateNonNegativeF32(-1e-3) = %v, want ErrOutOfDomain", err)
	}
	if v, err := ValidateUnitIntervalF32(0.75); err != nil || v != 0.75 {
		t.Fatalf("ValidateUnitIntervalF32(0.75) = (%v, %v)", v, err)
	}
	if _, err := ValidateUnitIntervalF32(1.1); !errors.Is(err, ErrOutOfDomain) {
		t.Fatalf("ValidateUnitIntervalF32(1.1) = %v, want ErrOutOfDomain", err)
	}
	if v, err := ValidateLogProbF32(-0.25); err != nil || v != -0.25 {
		t.Fatalf("ValidateLogProbF32(-0.25) = (%v, %v)", v, err)
	}
	if _, err := ValidateLogProbF32(0.1); !errors.Is(err, ErrOutOfDomain) {
		t.Fatalf("ValidateLogProbF32(0.1) = %v, want ErrOutOfDomain", err)
	}
	if IsValidDeviceAddr(0) {
		t.Fatal("IsValidDeviceAddr(0) = true, want false")
	}
	if !IsValidDeviceAddr(0x1000) {
		t.Fatal("IsValidDeviceAddr(0x1000) = false, want true")
	}

	// Numeric status latch
	if err := ResetNumericStatus(); err != nil {
		t.Fatalf("ResetNumericStatus: %v", err)
	}
	status, err := NumericStatus()
	if err != nil {
		t.Fatalf("NumericStatus: %v", err)
	}
	if !status.IsClean || status.HasNaN || status.HasPosInf || status.HasNegInf {
		t.Fatalf("expected clean numeric status after reset, got %+v", status)
	}

	// ClipAndVerifyGrads
	g, err := NewTensorFromFloat32([]float32{3, 4}, []int64{2})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(g): %v", err)
	}
	defer g.Close()
	totalNorm, err := ClipAndVerifyGrads([]*Tensor{g}, 1.0)
	if err != nil {
		t.Fatalf("ClipAndVerifyGrads: %v", err)
	}
	if !almostEqualF32(totalNorm, 1.0, 1e-4) {
		t.Fatalf("ClipAndVerifyGrads totalNorm = %v, want 1.0", totalNorm)
	}
	gClipped, err := g.ToFloat32()
	if err != nil {
		t.Fatalf("g.ToFloat32: %v", err)
	}
	if !almostEqualF32(gClipped[0], 0.6, 1e-4) || !almostEqualF32(gClipped[1], 0.8, 1e-4) {
		t.Fatalf("clipped grad = %v, want [0.6 0.8]", gClipped)
	}

	// Double-Close safety on FiniteTensor & MaskSafeTensor
	if err := fin.Close(); err != nil {
		t.Fatalf("fin.Close #1: %v", err)
	}
	if err := fin.Close(); err != nil {
		t.Fatalf("fin.Close #2: %v", err)
	}
	if err := mask.Close(); err != nil {
		t.Fatalf("mask.Close #1: %v", err)
	}
	if err := mask.Close(); err != nil {
		t.Fatalf("mask.Close #2: %v", err)
	}
}

func TestComputeQuantizedAndFusedDecode(t *testing.T) {
	const (
		batch = 2
		outF  = 4
		inF   = 256
	)
	wData := make([]float32, outF*inF)
	for i := range wData {
		wData[i] = float32((i%37)-18) * 0.05
	}
	xData := make([]float32, batch*inF)
	for i := range xData {
		xData[i] = float32((i%19)-9) * 0.03
	}
	biasData := []float32{0.1, -0.2, 0.3, -0.4}

	w, err := NewTensorFromFloat32(wData, []int64{outF, inF})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(w): %v", err)
	}
	defer w.Close()
	x, err := NewTensorFromFloat32(xData, []int64{batch, inF})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(x): %v", err)
	}
	defer x.Close()
	bias, err := NewTensorFromFloat32(biasData, []int64{outF})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(bias): %v", err)
	}
	defer bias.Close()

	refT, err := x.Matmul(w, true)
	if err != nil {
		t.Fatalf("reference matmul: %v", err)
	}
	defer refT.Close()
	ref, err := refT.ToFloat32()
	if err != nil {
		t.Fatalf("ref.ToFloat32: %v", err)
	}
	refBias := make([]float32, len(ref))
	for r := 0; r < batch; r++ {
		for c := 0; c < outF; c++ {
			refBias[r*outF+c] = ref[r*outF+c] + biasData[c]
		}
	}

	// 1. FP8 E4M3 per-channel + scaled linear (with and without bias)
	wFp8, wScale, err := QuantizeFp8E4M3(w, true)
	if err != nil {
		t.Fatalf("QuantizeFp8E4M3: %v", err)
	}
	defer wFp8.Close()
	defer wScale.Close()

	yFp8, err := Fp8ScaledLinear(x, wFp8, wScale, false, nil)
	if err != nil {
		t.Fatalf("Fp8ScaledLinear(nil bias): %v", err)
	}
	defer yFp8.Close()
	yFp8Vals, _ := yFp8.ToFloat32()
	if cos := cosineSimF32(yFp8Vals, ref); cos < 0.99 {
		t.Fatalf("FP8 linear cosine similarity = %.6f, want >= 0.99", cos)
	}

	yFp8Bias, err := Fp8ScaledLinear(x, wFp8, wScale, false, bias)
	if err != nil {
		t.Fatalf("Fp8ScaledLinear(with bias): %v", err)
	}
	defer yFp8Bias.Close()
	yFp8BiasVals, _ := yFp8Bias.ToFloat32()
	if cos := cosineSimF32(yFp8BiasVals, refBias); cos < 0.99 {
		t.Fatalf("FP8 linear+bias cosine similarity = %.6f, want >= 0.99", cos)
	}

	// 2. GGUF Q4_K & Q8_0 pack, dequantize, linear
	rawQ4K, err := PackGgufQ4K(w)
	if err != nil {
		t.Fatalf("PackGgufQ4K: %v", err)
	}
	defer rawQ4K.Close()
	yQ4K, err := GgufLinear(x, rawQ4K, outF, inF, GgufQ4_K, nil)
	if err != nil {
		t.Fatalf("GgufLinear(Q4_K): %v", err)
	}
	defer yQ4K.Close()
	yQ4KVals, _ := yQ4K.ToFloat32()
	if cos := cosineSimF32(yQ4KVals, ref); cos < 0.97 {
		t.Fatalf("GGUF Q4_K linear cosine similarity = %.6f, want >= 0.97", cos)
	}

	rawQ80, err := PackGgufQ80(w)
	if err != nil {
		t.Fatalf("PackGgufQ80: %v", err)
	}
	defer rawQ80.Close()
	dqQ80, err := GgufDequantize(rawQ80, outF, inF, GgufQ8_0)
	if err != nil {
		t.Fatalf("GgufDequantize(Q8_0): %v", err)
	}
	defer dqQ80.Close()
	dqQ80Vals, _ := dqQ80.ToFloat32()
	if cos := cosineSimF32(dqQ80Vals, wData); cos < 0.999 {
		t.Fatalf("GGUF Q8_0 dequantize cosine similarity = %.6f, want >= 0.999", cos)
	}
	yQ80, err := GgufLinear(x, rawQ80, outF, inF, GgufQ8_0, bias)
	if err != nil {
		t.Fatalf("GgufLinear(Q8_0): %v", err)
	}
	defer yQ80.Close()
	yQ80Vals, _ := yQ80.ToFloat32()
	if cos := cosineSimF32(yQ80Vals, refBias); cos < 0.999 {
		t.Fatalf("GGUF Q8_0 linear+bias cosine similarity = %.6f, want >= 0.999", cos)
	}

	// 3. Group-INT4 asymmetric & symmetric pack + linear
	qwAsym, scAsym, qzAsym, err := PackGroupInt4(w, 64, false)
	if err != nil {
		t.Fatalf("PackGroupInt4(asymmetric): %v", err)
	}
	defer qwAsym.Close()
	defer scAsym.Close()
	defer qzAsym.Close()
	if qzAsym == nil {
		t.Fatal("asymmetric PackGroupInt4 returned nil qzeros")
	}
	yInt4Asym, err := GroupInt4Linear(x, qwAsym, scAsym, qzAsym, 64, nil)
	if err != nil {
		t.Fatalf("GroupInt4Linear(asymmetric): %v", err)
	}
	defer yInt4Asym.Close()
	yInt4AsymVals, _ := yInt4Asym.ToFloat32()
	if cos := cosineSimF32(yInt4AsymVals, ref); cos < 0.98 {
		t.Fatalf("Group-INT4 asymmetric linear cosine similarity = %.6f, want >= 0.98", cos)
	}

	qwSym, scSym, qzSym, err := PackGroupInt4(w, 64, true)
	if err != nil {
		t.Fatalf("PackGroupInt4(symmetric): %v", err)
	}
	defer qwSym.Close()
	defer scSym.Close()
	if qzSym != nil {
		t.Fatal("symmetric PackGroupInt4 returned non-nil qzeros")
	}
	yInt4Sym, err := GroupInt4Linear(x, qwSym, scSym, nil, 64, bias)
	if err != nil {
		t.Fatalf("GroupInt4Linear(symmetric): %v", err)
	}
	defer yInt4Sym.Close()
	yInt4SymVals, _ := yInt4Sym.ToFloat32()
	if cos := cosineSimF32(yInt4SymVals, refBias); cos < 0.98 {
		t.Fatalf("Group-INT4 symmetric linear+bias cosine similarity = %.6f, want >= 0.98", cos)
	}

	// 4. FusedResidualRmsNorm exact parity
	resIn := []float32{1.0, -2.0, 0.5, 1.5, -0.5, 0.25, 2.0, -1.0}
	deltaIn := []float32{0.5, 1.0, -0.5, 0.5, 1.5, 0.75, -1.0, 2.0}
	gammaIn := []float32{1.2, 0.8, 1.5, 0.5}
	const eps = float32(1e-6)

	tRes, _ := NewTensorFromFloat32(resIn, []int64{2, 4})
	defer tRes.Close()
	tDelta, _ := NewTensorFromFloat32(deltaIn, []int64{2, 4})
	defer tDelta.Close()
	tGamma, _ := NewTensorFromFloat32(gammaIn, []int64{4})
	defer tGamma.Close()

	newResT, normedT, err := FusedResidualRmsNorm(tRes, tDelta, tGamma, eps)
	if err != nil {
		t.Fatalf("FusedResidualRmsNorm: %v", err)
	}
	defer newResT.Close()
	defer normedT.Close()
	newRes, _ := newResT.ToFloat32()
	normed, _ := normedT.ToFloat32()

	for r := 0; r < 2; r++ {
		var sqSum float64
		for c := 0; c < 4; c++ {
			idx := r*4 + c
			wantR := resIn[idx] + deltaIn[idx]
			if !almostEqualF32(newRes[idx], wantR, 1e-5) {
				t.Fatalf("newRes[%d] = %v, want %v", idx, newRes[idx], wantR)
			}
			sqSum += float64(wantR) * float64(wantR)
		}
		invRms := 1.0 / math.Sqrt(sqSum/4.0+float64(eps))
		for c := 0; c < 4; c++ {
			idx := r*4 + c
			wantN := float32(float64(resIn[idx]+deltaIn[idx]) * invRms * float64(gammaIn[c]))
			if !almostEqualF32(normed[idx], wantN, 1e-5) {
				t.Fatalf("normed[%d] = %v, want %v", idx, normed[idx], wantN)
			}
		}
	}

	// 5. FusedSiluMul exact parity
	siluT, err := FusedSiluMul(tRes, tDelta)
	if err != nil {
		t.Fatalf("FusedSiluMul: %v", err)
	}
	defer siluT.Close()
	siluVals, _ := siluT.ToFloat32()
	for i := range resIn {
		g := float64(resIn[i])
		want := float32((g / (1.0 + math.Exp(-g))) * float64(deltaIn[i]))
		if !almostEqualF32(siluVals[i], want, 1e-5) {
			t.Fatalf("FusedSiluMul[%d] = %v, want %v", i, siluVals[i], want)
		}
	}
}

func TestServeCalibratedDecisionAndDecodeBuckets(t *testing.T) {
	// 1. ScoreDecisionCandidates (Choice & OrdinalScore)
	scores := []float64{0.2, 2.5, -0.5}
	choiceProbs, choiceSum, err := ScoreDecisionCandidates(scores, 1.0, nil)
	if err != nil {
		t.Fatalf("ScoreDecisionCandidates(choice): %v", err)
	}
	if choiceSum.BestIndex != 1 {
		t.Fatalf("choice BestIndex = %d, want 1", choiceSum.BestIndex)
	}
	if !almostEqualF64(choiceProbs[0]+choiceProbs[1]+choiceProbs[2], 1.0, 1e-12) {
		t.Fatalf("choice probs do not sum to 1: %v", choiceProbs)
	}

	levels := []float64{1.0, 3.0, 5.0}
	ordProbs, ordSum, err := ScoreDecisionCandidates(scores, 1.0, levels)
	if err != nil {
		t.Fatalf("ScoreDecisionCandidates(ordinal): %v", err)
	}
	if ordSum.BestIndex != 1 || ordSum.ExpectedScore <= 2.5 || ordSum.ExpectedScore >= 3.5 {
		t.Fatalf("unexpected ordinal summary: %+v (probs=%v)", ordSum, ordProbs)
	}

	// 2. FitTemperatureNewton on overconfident logits -> T > 1.0
	logitsFlat := []float64{
		4.0, 0.0, 0.0,
		0.0, 4.0, 0.0,
		4.0, 0.0, 0.0, // misclassified (target=2) -> overconfident
		0.0, 0.0, 4.0,
	}
	targets := []int{0, 1, 2, 2}
	fittedT, err := FitTemperatureNewton(logitsFlat, 4, 3, targets, 64)
	if err != nil {
		t.Fatalf("FitTemperatureNewton: %v", err)
	}
	if !(fittedT > 1.0) || math.IsNaN(fittedT) || math.IsInf(fittedT, 0) {
		t.Fatalf("fitted temperature = %v, want finite T > 1.0", fittedT)
	}

	// 3. ComputeCalibrationMetrics
	probsFlat := []float64{
		0.9, 0.05, 0.05,
		0.1, 0.8, 0.1,
		0.2, 0.2, 0.6,
	}
	calTargets := []int{0, 1, 2}
	metrics, err := ComputeCalibrationMetrics(probsFlat, 3, 3, calTargets, 5)
	if err != nil {
		t.Fatalf("ComputeCalibrationMetrics: %v", err)
	}
	if metrics.SampleCount != 3 || !almostEqualF64(metrics.Accuracy, 1.0, 1e-12) {
		t.Fatalf("unexpected calibration metrics: %+v", metrics)
	}

	// 4. EvaluateEscalationGate (fast accept vs escalate)
	fastRes, err := EvaluateEscalationGate([]float64{0.92, 0.05, 0.03}, 0.75, 0.20, 0.60)
	if err != nil {
		t.Fatalf("EvaluateEscalationGate(fast): %v", err)
	}
	if !fastRes.FastAccepted || fastRes.Reasons != 0 {
		t.Fatalf("expected fast accept, got %+v", fastRes)
	}

	escRes, err := EvaluateEscalationGate([]float64{0.36, 0.34, 0.30}, 0.75, 0.20, 0.60)
	if err != nil {
		t.Fatalf("EvaluateEscalationGate(escalate): %v", err)
	}
	if escRes.FastAccepted {
		t.Fatalf("expected escalation, got %+v", escRes)
	}
	if !escRes.HasLowConfidence() || !escRes.HasNarrowMargin() || !escRes.HasHighEntropy() || escRes.HasHighOrdinalDispersion() {
		t.Fatalf("unexpected escalation reason bits: %+v", escRes)
	}

	// 5. DecodeGraphBucketRunner
	runner, err := NewDecodeGraphBucketRunner([]int{1, 2, 4, 8})
	if err != nil {
		t.Fatalf("NewDecodeGraphBucketRunner: %v", err)
	}
	defer runner.Close()

	bucket, found, err := runner.SelectBucket(3)
	if err != nil || !found || bucket != 4 {
		t.Fatalf("SelectBucket(3) = (%d, %v, %v), want (4, true, nil)", bucket, found, err)
	}
	if _, foundBig, err := runner.SelectBucket(32); err != nil || foundBig {
		t.Fatalf("SelectBucket(32) = (found=%v, err=%v), want (false, nil)", foundBig, err)
	}
	if err := runner.MarkCaptured(4); err != nil {
		t.Fatalf("MarkCaptured(4): %v", err)
	}
	stats, err := runner.SnapshotStats()
	if err != nil || len(stats) != 4 {
		t.Fatalf("SnapshotStats() = (%v, %v)", stats, err)
	}
	sawCaptured4 := false
	for _, s := range stats {
		if s.BucketSize == 4 && s.Captured {
			sawCaptured4 = true
		}
	}
	if !sawCaptured4 {
		t.Fatalf("bucket 4 was not marked captured in stats: %+v", stats)
	}

	// Default buckets & double Close idempotency
	defRunner, err := NewDecodeGraphBucketRunner(nil)
	if err != nil {
		t.Fatalf("NewDecodeGraphBucketRunner(nil): %v", err)
	}
	if err := defRunner.Close(); err != nil {
		t.Fatalf("defRunner.Close #1: %v", err)
	}
	if err := defRunner.Close(); err != nil {
		t.Fatalf("defRunner.Close #2: %v", err)
	}
}

func TestRLUniversalRLCDAndMaskedSurrogates(t *testing.T) {
	// 1. GrpoAdvantages
	advs, err := GrpoAdvantages([]uint64{1, 1, 2, 2}, []float32{1.0, 3.0, 10.0, 10.0}, true, 1e-8)
	if err != nil {
		t.Fatalf("GrpoAdvantages: %v", err)
	}
	if len(advs) != 4 || !almostEqualF32(advs[0]+advs[1], 0.0, 1e-5) || !almostEqualF32(advs[2], 0.0, 1e-5) || !almostEqualF32(advs[3], 0.0, 1e-5) {
		t.Fatalf("unexpected GrpoAdvantages: %v", advs)
	}

	// 2. CalibratedDecisionLoss across all 4 proper scoring rules + central finite-difference grad check
	logits := []float64{0.6, 1.4, -0.3}
	refLogits := []float64{0.2, 0.5, 0.1}
	rules := []ProperScoringRule{ScoringLog, ScoringBrier, ScoringSpherical, ScoringHybrid}
	for _, rule := range rules {
		probs, dLogits, res, err := CalibratedDecisionLoss(logits, refLogits, 1, rule, 0.2, 1.2)
		if err != nil {
			t.Fatalf("CalibratedDecisionLoss(rule=%d): %v", rule, err)
		}
		if res.PredictedClass != 1 || !res.IsCorrect || res.KLAnchor <= 0 {
			t.Fatalf("rule=%d unexpected result: %+v", rule, res)
		}
		if !almostEqualF64(probs[0]+probs[1]+probs[2], 1.0, 1e-12) {
			t.Fatalf("rule=%d probs do not sum to 1: %v", rule, probs)
		}

		const fdEps = 1e-6
		for i := range logits {
			lp := append([]float64(nil), logits...)
			lm := append([]float64(nil), logits...)
			lp[i] += fdEps
			lm[i] -= fdEps
			_, _, rp, err := CalibratedDecisionLoss(lp, refLogits, 1, rule, 0.2, 1.2)
			if err != nil {
				t.Fatalf("fd +eps failed: %v", err)
			}
			_, _, rm, err := CalibratedDecisionLoss(lm, refLogits, 1, rule, 0.2, 1.2)
			if err != nil {
				t.Fatalf("fd -eps failed: %v", err)
			}
			fd := (rp.TotalLoss - rm.TotalLoss) / (2.0 * fdEps)
			if !almostEqualF64(dLogits[i], fd, 1e-6) {
				t.Fatalf("rule=%d dLogits[%d]=%.8f != fd=%.8f", rule, i, dLogits[i], fd)
			}
		}

		rew, err := RlcdReward(probs, 1, rule)
		if err != nil {
			t.Fatalf("RlcdReward(rule=%d): %v", rule, err)
		}
		if rew < 0.0 || rew > 1.0 || math.IsNaN(rew) {
			t.Fatalf("RlcdReward(rule=%d) = %v, want in [0, 1]", rule, rew)
		}
	}

	// 3. Masked PPO-Clip + finite-difference check on unclipped active tokens
	newLP := []float32{-0.85, -0.58, -1.02, -0.75, -0.49}
	oldLP := []float32{-0.90, -0.60, -1.00, -0.80, -0.50}
	adv := []float32{1.0, 0.5, -0.5, 1.2, -0.3}
	mask := []float32{0.0, 1.0, 1.0, 0.0, 1.0}

	ppoGrads, ppoSum, err := PpoClipLossMasked(newLP, oldLP, adv, mask, 0.2)
	if err != nil {
		t.Fatalf("PpoClipLossMasked: %v", err)
	}
	if ppoGrads[0] != 0 || ppoGrads[3] != 0 {
		t.Fatalf("masked PPO grads must be 0, got %v", ppoGrads)
	}
	if math.IsNaN(ppoSum.TotalLoss) || math.IsInf(ppoSum.TotalLoss, 0) {
		t.Fatalf("non-finite PPO loss: %+v", ppoSum)
	}
	const ppoEps = float32(1e-3)
	for _, idx := range []int{1, 2, 4} {
		lpPlus := append([]float32(nil), newLP...)
		lpMinus := append([]float32(nil), newLP...)
		lpPlus[idx] += ppoEps
		lpMinus[idx] -= ppoEps
		_, sp, err := PpoClipLossMasked(lpPlus, oldLP, adv, mask, 0.2)
		if err != nil {
			t.Fatalf("PPO fd +eps: %v", err)
		}
		_, sm, err := PpoClipLossMasked(lpMinus, oldLP, adv, mask, 0.2)
		if err != nil {
			t.Fatalf("PPO fd -eps: %v", err)
		}
		fd := (sp.TotalLoss - sm.TotalLoss) / (2.0 * float64(ppoEps))
		if !almostEqualF64(float64(ppoGrads[idx]), fd, 1e-3) {
			t.Fatalf("PPO grad[%d] = %.6f != fd = %.6f", idx, ppoGrads[idx], fd)
		}
	}

	// 4. Masked CISPO: exact detached clipped IS gradient + zero masked grads
	cispoGrads, cispoSum, err := CispoLossMasked(newLP, oldLP, adv, mask, 0.2, 0.28)
	if err != nil {
		t.Fatalf("CispoLossMasked: %v", err)
	}
	if cispoGrads[0] != 0 || cispoGrads[3] != 0 {
		t.Fatalf("masked CISPO grads must be 0, got %v", cispoGrads)
	}
	if math.IsNaN(cispoSum.TotalLoss) || math.IsInf(cispoSum.TotalLoss, 0) {
		t.Fatalf("non-finite CISPO loss: %+v", cispoSum)
	}
	for _, idx := range []int{1, 2, 4} {
		r := math.Exp(float64(newLP[idx]) - float64(oldLP[idx]))
		if r < 0.8 {
			r = 0.8
		}
		if r > 1.28 {
			r = 1.28
		}
		wantG := -r * float64(adv[idx]) / 3.0
		if !almostEqualF64(float64(cispoGrads[idx]), wantG, 1e-5) {
			t.Fatalf("CISPO grad[%d] = %.6f, want %.6f", idx, cispoGrads[idx], wantG)
		}
	}

	// 5. Masked GSPO across 2 packed sequences + finite-difference check
	seqLens := []int{3, 2}
	gspoGrads, gspoSum, err := GspoLossMasked(newLP, oldLP, adv, mask, seqLens, 0.2)
	if err != nil {
		t.Fatalf("GspoLossMasked: %v", err)
	}
	if gspoGrads[0] != 0 || gspoGrads[3] != 0 {
		t.Fatalf("masked GSPO grads must be 0, got %v", gspoGrads)
	}
	if math.IsNaN(gspoSum.TotalLoss) || math.IsInf(gspoSum.TotalLoss, 0) {
		t.Fatalf("non-finite GSPO loss: %+v", gspoSum)
	}
	for _, idx := range []int{1, 2, 4} {
		lpPlus := append([]float32(nil), newLP...)
		lpMinus := append([]float32(nil), newLP...)
		lpPlus[idx] += ppoEps
		lpMinus[idx] -= ppoEps
		_, sp, err := GspoLossMasked(lpPlus, oldLP, adv, mask, seqLens, 0.2)
		if err != nil {
			t.Fatalf("GSPO fd +eps: %v", err)
		}
		_, sm, err := GspoLossMasked(lpMinus, oldLP, adv, mask, seqLens, 0.2)
		if err != nil {
			t.Fatalf("GSPO fd -eps: %v", err)
		}
		fd := (sp.TotalLoss - sm.TotalLoss) / (2.0 * float64(ppoEps))
		if !almostEqualF64(float64(gspoGrads[idx]), fd, 1e-3) {
			t.Fatalf("GSPO grad[%d] = %.6f != fd = %.6f", idx, gspoGrads[idx], fd)
		}
	}

	// 6. DpoLoss (Sigmoid with ref + SimPO reference-free)
	pc := []float32{-1.0, -0.8}
	pr := []float32{-2.0, -1.5}
	rc := []float32{-1.2, -0.9}
	rr := []float32{-1.8, -1.4}
	cg, rg, dpoSum, err := DpoLoss(pc, pr, rc, rr, 0.1, DpoSigmoid, 0.0, 0.0)
	if err != nil {
		t.Fatalf("DpoLoss(Sigmoid): %v", err)
	}
	if len(cg) != 2 || len(rg) != 2 || dpoSum.Loss <= 0 || dpoSum.Accuracy != 1.0 {
		t.Fatalf("unexpected DpoLoss(Sigmoid): cg=%v rg=%v sum=%+v", cg, rg, dpoSum)
	}
	cgSim, rgSim, simSum, err := DpoLoss(pc, pr, nil, nil, 2.0, DpoSimPO, 0.0, 0.5)
	if err != nil {
		t.Fatalf("DpoLoss(SimPO): %v", err)
	}
	if len(cgSim) != 2 || len(rgSim) != 2 || math.IsNaN(simSum.Loss) {
		t.Fatalf("unexpected DpoLoss(SimPO): %+v", simSum)
	}
}

func TestTranslateCentralHub(t *testing.T) {
	dialects, err := SupportedDialectsJSON()
	if err != nil {
		t.Fatalf("SupportedDialectsJSON: %v", err)
	}
	for _, d := range []string{"synop_rust", "synop_python", "pytorch", "huggingface", "jax_flax_linen", "jax_flax_nnx", "jax_pure"} {
		if !strings.Contains(dialects, d) {
			t.Fatalf("SupportedDialectsJSON missing %q: %s", d, dialects)
		}
	}

	families, err := SupportedHFFamiliesJSON()
	if err != nil {
		t.Fatalf("SupportedHFFamiliesJSON: %v", err)
	}
	if !strings.Contains(families, "llama") || !strings.Contains(families, "qwen3") {
		t.Fatalf("SupportedHFFamiliesJSON missing expected families: %s", families)
	}

	llamaCfg := `{
		"model_type": "llama",
		"architectures": ["LlamaForCausalLM"],
		"vocab_size": 128,
		"hidden_size": 32,
		"intermediate_size": 64,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"rms_norm_eps": 1e-6,
		"rope_theta": 10000.0,
		"tie_word_embeddings": true
	}`

	ir, err := IngestHFConfig(llamaCfg, "TinyLlamaGo")
	if err != nil {
		t.Fatalf("IngestHFConfig: %v", err)
	}
	if !strings.Contains(ir, `"name":"TinyLlamaGo"`) {
		t.Fatalf("IngestHFConfig missing override name: %s", ir)
	}

	flaxReceipt, err := TranspileHFConfig(llamaCfg, "jax_flax_linen", "TinyLlamaFlax")
	if err != nil {
		t.Fatalf("TranspileHFConfig: %v", err)
	}
	if !strings.Contains(flaxReceipt, `"target_dialect":"jax_flax_linen"`) {
		t.Fatalf("TranspileHFConfig unexpected output: %s", flaxReceipt)
	}

	hfReceipt, err := TranspileIR(ir, "huggingface")
	if err != nil {
		t.Fatalf("TranspileIR: %v", err)
	}
	if !strings.Contains(hfReceipt, `"target_dialect":"huggingface"`) {
		t.Fatalf("TranspileIR unexpected output: %s", hfReceipt)
	}

	woven, err := WeaveAll(ir)
	if err != nil {
		t.Fatalf("WeaveAll: %v", err)
	}
	if !strings.Contains(woven, `"synop_rust":{`) || !strings.Contains(woven, `"jax_pure":{`) {
		t.Fatalf("WeaveAll missing expected dialect keys")
	}

	wplan, err := BuildWeightPlan(ir, "jax_flax_linen")
	if err != nil {
		t.Fatalf("BuildWeightPlan: %v", err)
	}
	if !strings.Contains(wplan.PlanJSON, "transpose_2d") || !strings.Contains(wplan.PythonScript, "def remap_weights(") {
		t.Fatalf("BuildWeightPlan missing expected plan/script content")
	}

	impureIR := `{
		"schema_version": 1,
		"name": "ImpureBlockGo",
		"source_dialect": "pytorch",
		"architecture_family": "custom",
		"inputs": [{"name": "x", "shape": [-1, 8], "dtype": "f32"}],
		"outputs": [{"name": "out", "shape": [-1, 8], "dtype": "f32"}],
		"layers": [],
		"nodes": [
			{"id": "n0", "inputs": ["x"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "inplace_flagged", "original_op": "relu_"},
			{"id": "noise", "inputs": [], "output_shape": [1, 8], "output_dtype": "f32", "mask_safe": false, "op": "random_normal", "prng_key": "", "shape": [1, 8]},
			{"id": "out", "inputs": ["n0", "noise"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "add"}
		],
		"params": [],
		"metadata": {},
		"rewrites": []
	}`
	verifyRep, err := PurifyAndVerify(impureIR)
	if err != nil {
		t.Fatalf("PurifyAndVerify: %v", err)
	}
	if !strings.Contains(verifyRep, `"passed":true`) || !strings.Contains(verifyRep, `"rewrites_applied":2`) {
		t.Fatalf("PurifyAndVerify unexpected report: %s", verifyRep)
	}

	// Layout roundtrips: 2D, OIHW<->HWIO, Fuse<->Split QKV, RoPE Interleaved<->Half
	mat2d := []float32{0, 1, 2, 3, 4, 5}
	t2d, err := Transpose2DF32(mat2d, 2, 3)
	if err != nil {
		t.Fatalf("Transpose2DF32: %v", err)
	}
	rt2d, err := Transpose2DF32(t2d, 3, 2)
	if err != nil {
		t.Fatalf("Transpose2DF32 roundtrip: %v", err)
	}
	for i := range mat2d {
		if rt2d[i] != mat2d[i] {
			t.Fatalf("Transpose2DF32 roundtrip mismatch at %d", i)
		}
	}

	conv := make([]float32, 24)
	for i := range conv {
		conv[i] = float32(i + 1)
	}
	hwio, err := TransposeOIHWToHWIOF32(conv, 2, 3, 2, 2)
	if err != nil {
		t.Fatalf("TransposeOIHWToHWIOF32: %v", err)
	}
	oihw, err := TransposeHWIOToOIHWF32(hwio, 2, 2, 3, 2)
	if err != nil {
		t.Fatalf("TransposeHWIOToOIHWF32: %v", err)
	}
	for i := range conv {
		if oihw[i] != conv[i] {
			t.Fatalf("OIHW<->HWIO roundtrip mismatch at %d", i)
		}
	}

	q := []float32{1, 2, 3, 4, 5, 6}
	k := []float32{10, 20, 30}
	v := []float32{100, 200, 300}
	fused, err := FuseQKVF32(q, k, v, 2, 1, 1, 3)
	if err != nil {
		t.Fatalf("FuseQKVF32: %v", err)
	}
	split, err := SplitFusedQKVF32(fused, 2, 1, 1, 3)
	if err != nil {
		t.Fatalf("SplitFusedQKVF32: %v", err)
	}
	if len(split.Q) != len(q) || len(split.K) != len(k) || len(split.V) != len(v) || split.V[2] != 300 {
		t.Fatalf("QKV fuse/split mismatch: %+v", split)
	}

	rope := make([]float32, 2*4*3)
	for i := range rope {
		rope[i] = float32(i) * 0.25
	}
	ropeHalf, err := RopeInterleavedToHalfF32(rope, 2, 4, 3)
	if err != nil {
		t.Fatalf("RopeInterleavedToHalfF32: %v", err)
	}
	ropeBack, err := RopeHalfToInterleavedF32(ropeHalf, 2, 4, 3)
	if err != nil {
		t.Fatalf("RopeHalfToInterleavedF32: %v", err)
	}
	for i := range rope {
		if ropeBack[i] != rope[i] {
			t.Fatalf("RoPE roundtrip mismatch at %d", i)
		}
	}

	// Equivalence & Hub Certification
	eqPass, err := VerifyEquivalenceF32([]float32{1.0, -2.0, 3.5}, []float32{1.00001, -1.99999, 3.50001}, 1e-4, 1e-5)
	if err != nil || !eqPass.Passed || eqPass.NonFiniteCount != 0 {
		t.Fatalf("VerifyEquivalenceF32(pass) = (%+v, %v)", eqPass, err)
	}
	eqNaN, err := VerifyEquivalenceF32([]float32{1.0, 2.0}, []float32{1.0, float32(math.NaN())}, 1e-2, 1e-2)
	if err != nil || eqNaN.Passed || eqNaN.NonFiniteCount != 1 {
		t.Fatalf("VerifyEquivalenceF32(NaN) = (%+v, %v)", eqNaN, err)
	}

	certIR := `{
		"schema_version": 1,
		"name": "TinySwiGluGoCert",
		"source_dialect": "synop_rust",
		"architecture_family": "mlp",
		"inputs": [{"name": "x", "shape": [-1, 8], "dtype": "f32"}],
		"outputs": [{"name": "out", "shape": [-1, 4], "dtype": "f32"}],
		"layers": [
			{"name": "norm", "kind": "rmsnorm", "dim": 8, "eps": 1e-6},
			{"name": "mlp", "kind": "swiglu_mlp", "hidden_size": 8, "intermediate_size": 16, "bias": false},
			{"name": "proj", "kind": "linear", "in_features": 8, "out_features": 4, "bias": true}
		],
		"nodes": [
			{"id": "h0", "inputs": ["x"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "call_layer", "layer_name": "norm"},
			{"id": "h1", "inputs": ["h0"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "call_layer", "layer_name": "mlp"},
			{"id": "h2", "inputs": ["x", "h1"], "output_shape": [-1, 8], "output_dtype": "f32", "mask_safe": false, "op": "residual_add"},
			{"id": "out", "inputs": ["h2"], "output_shape": [-1, 4], "output_dtype": "f32", "mask_safe": false, "op": "call_layer", "layer_name": "proj"}
		],
		"params": [],
		"metadata": {},
		"rewrites": []
	}`
	cert, err := CertifyModelHub(certIR, []int{1, 2, 4}, 1337, true)
	if err != nil {
		t.Fatalf("CertifyModelHub: %v", err)
	}
	if !cert.Summary.Certified || !cert.Summary.AllFinite || !cert.Summary.GradCheckPassed || cert.Summary.DimsTestedCount != 3 || !strings.Contains(cert.ReportJSON, `"all_finite":true`) {
		t.Fatalf("unexpected CertifyModelHub result: %+v", cert.Summary)
	}

	// RewriteRegistry ops, symbol & kwarg projection
	opsJSON, err := ListRewriteOpsJSON()
	if err != nil || !strings.Contains(opsJSON, "synop::op::silu") {
		t.Fatalf("ListRewriteOpsJSON = (%q, %v)", opsJSON, err)
	}
	symRule, err := SymbolThroughHubJSON("pytorch", "F.silu", "jax_flax_linen")
	if err != nil || !strings.Contains(symRule, `"target_expr":"jnn.silu"`) {
		t.Fatalf("SymbolThroughHubJSON = (%q, %v)", symRule, err)
	}
	kwProj, err := KwargThroughHubJSON("pytorch", "synop::op::softmax", "dim", "jax_flax_linen")
	if err != nil || !strings.Contains(kwProj, `"target_kwarg":"axis"`) {
		t.Fatalf("KwargThroughHubJSON = (%q, %v)", kwProj, err)
	}
}

func TestDory2AndDLoopPrimitives(t *testing.T) {
	// 1. GatedDeltaProductRecurrence (n_h=3, GVA H_v=4, H_k=2, D_k=4, D_v=2, allowNegEigval=true & false)
	const (
		gdpB  int64 = 1
		gdpS  int64 = 2
		gdpNh int64 = 3
		gdpHk int64 = 2
		gdpHv int64 = 4
		gdpDk int64 = 4
		gdpDv int64 = 2
	)
	qData := make([]float32, gdpB*gdpS*gdpHk*gdpDk)
	for i := range qData {
		qData[i] = 0.25 * float32(i+1)
	}
	kData := make([]float32, gdpB*gdpS*gdpNh*gdpHk*gdpDk)
	for i := range kData {
		kData[i] = 0.15 * float32((i%7)-3)
	}
	vData := make([]float32, gdpB*gdpS*gdpNh*gdpHv*gdpDv)
	for i := range vData {
		vData[i] = 0.20 * float32((i%5)-2)
	}
	aData := make([]float32, gdpB*gdpS*gdpHv)
	for i := range aData {
		aData[i] = 0.1*float32((i%4)-2) + 0.05
	}
	bData := make([]float32, gdpB*gdpS*gdpNh*gdpHv)
	for i := range bData {
		bData[i] = -0.4 + 0.08*float32(i)
	}
	aLogData := []float32{-0.5, -0.3, -0.4, -0.2}
	dtBiasData := []float32{0.05, -0.05, 0.02, -0.02}

	tQ, err := NewTensorFromFloat32(qData, []int64{gdpB, gdpS, gdpHk, gdpDk})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(q): %v", err)
	}
	defer tQ.Close()
	tK, err := NewTensorFromFloat32(kData, []int64{gdpB, gdpS, gdpNh, gdpHk, gdpDk})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(k): %v", err)
	}
	defer tK.Close()
	tV, err := NewTensorFromFloat32(vData, []int64{gdpB, gdpS, gdpNh, gdpHv, gdpDv})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(v): %v", err)
	}
	defer tV.Close()
	tA, err := NewTensorFromFloat32(aData, []int64{gdpB, gdpS, gdpHv})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(a): %v", err)
	}
	defer tA.Close()
	tB, err := NewTensorFromFloat32(bData, []int64{gdpB, gdpS, gdpNh, gdpHv})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(b): %v", err)
	}
	defer tB.Close()
	tALog, err := NewTensorFromFloat32(aLogData, []int64{gdpHv})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(aLog): %v", err)
	}
	defer tALog.Close()
	tDtBias, err := NewTensorFromFloat32(dtBiasData, []int64{gdpHv})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(dtBias): %v", err)
	}
	defer tDtBias.Close()

	statePos, err := Zeros([]int64{gdpB, gdpHv, gdpDk, gdpDv})
	if err != nil {
		t.Fatalf("Zeros(statePos): %v", err)
	}
	defer statePos.Close()
	stateNeg, err := Zeros([]int64{gdpB, gdpHv, gdpDk, gdpDv})
	if err != nil {
		t.Fatalf("Zeros(stateNeg): %v", err)
	}
	defer stateNeg.Close()

	yPosT, err := GatedDeltaProductRecurrence(tQ, tK, tV, tA, tB, tALog, tDtBias, false, statePos)
	if err != nil {
		t.Fatalf("GatedDeltaProductRecurrence(allowNegEigval=false): %v", err)
	}
	defer yPosT.Close()
	yNegT, err := GatedDeltaProductRecurrence(tQ, tK, tV, tA, tB, tALog, tDtBias, true, stateNeg)
	if err != nil {
		t.Fatalf("GatedDeltaProductRecurrence(allowNegEigval=true): %v", err)
	}
	defer yNegT.Close()

	yPos, err := yPosT.ToFloat32()
	if err != nil {
		t.Fatalf("yPosT.ToFloat32: %v", err)
	}
	yNeg, err := yNegT.ToFloat32()
	if err != nil {
		t.Fatalf("yNegT.ToFloat32: %v", err)
	}
	sNeg, err := stateNeg.ToFloat32()
	if err != nil {
		t.Fatalf("stateNeg.ToFloat32: %v", err)
	}
	wantOutLen := int(gdpB * gdpS * gdpHv * gdpDv)
	if len(yPos) != wantOutLen || len(yNeg) != wantOutLen {
		t.Fatalf("GDP output lengths = (%d, %d), want %d", len(yPos), len(yNeg), wantOutLen)
	}
	eigvalDiff := false
	for i := range yNeg {
		if math.IsNaN(float64(yPos[i])) || math.IsInf(float64(yPos[i]), 0) ||
			math.IsNaN(float64(yNeg[i])) || math.IsInf(float64(yNeg[i]), 0) {
			t.Fatalf("non-finite GDP output at %d: pos=%v neg=%v", i, yPos[i], yNeg[i])
		}
		if math.Abs(float64(yPos[i]-yNeg[i])) > 1e-5 {
			eigvalDiff = true
		}
	}
	if !eigvalDiff {
		t.Fatalf("expected allowNegEigval=true to differ from false: pos=%v neg=%v", yPos, yNeg)
	}
	stateMutated := false
	for i, sv := range sNeg {
		if math.IsNaN(float64(sv)) || math.IsInf(float64(sv), 0) {
			t.Fatalf("non-finite GDP state at %d: %v", i, sv)
		}
		if math.Abs(float64(sv)) > 1e-6 {
			stateMutated = true
		}
	}
	if !stateMutated {
		t.Fatalf("expected GDP stateInOut to be mutated in place, got %v", sNeg)
	}
	if _, err := GatedDeltaProductRecurrence(tQ, tK, tV, tA, tB, tALog, tDtBias, true, tQ); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("aliased stateInOut err = %v, want ErrInvalidArg", err)
	}

	// 2. AdalnRmsnorm (identity when scale=0, shift=0 + nonzero modulation)
	adalnXData := []float32{1.0, -2.0, 3.0, -4.0, 0.5, 1.5, -0.5, 2.5}
	adalnWData := []float32{1.0, 0.5, 1.5, 2.0}
	adalnZeroData := []float32{0.0, 0.0, 0.0, 0.0}
	adalnScaleData := []float32{0.2, -0.1, 0.5, 0.0}
	adalnShiftData := []float32{0.1, -0.2, 0.3, -0.4}
	const adalnEps = float32(1e-6)

	tAx, _ := NewTensorFromFloat32(adalnXData, []int64{2, 4})
	defer tAx.Close()
	tAw, _ := NewTensorFromFloat32(adalnWData, []int64{4})
	defer tAw.Close()
	tAz, _ := NewTensorFromFloat32(adalnZeroData, []int64{4})
	defer tAz.Close()
	tAsc, _ := NewTensorFromFloat32(adalnScaleData, []int64{4})
	defer tAsc.Close()
	tAsh, _ := NewTensorFromFloat32(adalnShiftData, []int64{4})
	defer tAsh.Close()

	yIdT, err := AdalnRmsnorm(tAx, tAw, tAz, tAz, adalnEps)
	if err != nil {
		t.Fatalf("AdalnRmsnorm(identity): %v", err)
	}
	defer yIdT.Close()
	yModT, err := AdalnRmsnorm(tAx, tAw, tAsc, tAsh, adalnEps)
	if err != nil {
		t.Fatalf("AdalnRmsnorm(modulated): %v", err)
	}
	defer yModT.Close()

	yId, _ := yIdT.ToFloat32()
	yMod, _ := yModT.ToFloat32()
	for r := 0; r < 2; r++ {
		var sqSum float64
		for c := 0; c < 4; c++ {
			v := float64(adalnXData[r*4+c])
			sqSum += v * v
		}
		invRms := 1.0 / math.Sqrt(sqSum/4.0+float64(adalnEps))
		for c := 0; c < 4; c++ {
			idx := r*4 + c
			wantRms := float32(float64(adalnXData[idx]) * invRms * float64(adalnWData[c]))
			if !almostEqualF32(yId[idx], wantRms, 1e-5) {
				t.Fatalf("AdalnRmsnorm identity[%d] = %v, want %v", idx, yId[idx], wantRms)
			}
			wantMod := wantRms*(1.0+adalnScaleData[c]) + adalnShiftData[c]
			if !almostEqualF32(yMod[idx], wantMod, 1e-5) {
				t.Fatalf("AdalnRmsnorm modulated[%d] = %v, want %v", idx, yMod[idx], wantMod)
			}
		}
	}
	if _, err := AdalnRmsnorm(tAx, tAw, tAz, tAz, float32(math.NaN())); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("AdalnRmsnorm(NaN eps) err = %v, want ErrNonFinite", err)
	}
	if _, err := AdalnRmsnorm(tAx, tAw, tAz, tAz, -1e-5); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("AdalnRmsnorm(negative eps) err = %v, want ErrInvalidArg", err)
	}

	// 3. AdaptiveDeltaStateUpdate (exact closed-form state + sigmoid(g) * softplus(a) * (proposal - state))
	adState := []float32{1.0, -0.5, 2.0, 0.25, -1.0, 0.75}
	adProp := []float32{3.0, 1.5, -2.0, 2.25, 1.0, -0.25}
	adGate := []float32{0.0, 1.0}
	adAlpha := []float32{0.5, -0.25, 1.2}

	tAdState, _ := NewTensorFromFloat32(adState, []int64{2, 3})
	defer tAdState.Close()
	tAdProp, _ := NewTensorFromFloat32(adProp, []int64{2, 3})
	defer tAdProp.Close()
	tAdGate, _ := NewTensorFromFloat32(adGate, []int64{2, 1})
	defer tAdGate.Close()
	tAdAlpha, _ := NewTensorFromFloat32(adAlpha, []int64{3})
	defer tAdAlpha.Close()

	adOutT, err := AdaptiveDeltaStateUpdate(tAdState, tAdProp, tAdGate, tAdAlpha)
	if err != nil {
		t.Fatalf("AdaptiveDeltaStateUpdate: %v", err)
	}
	defer adOutT.Close()
	adOut, _ := adOutT.ToFloat32()
	for r, gv := range adGate {
		sig := 1.0 / (1.0 + math.Exp(-float64(gv)))
		for c, av := range adAlpha {
			idx := r*3 + c
			sp := math.Log1p(math.Exp(float64(av)))
			want := float32(float64(adState[idx]) + sig*sp*float64(adProp[idx]-adState[idx]))
			if !almostEqualF32(adOut[idx], want, 1e-5) {
				t.Fatalf("AdaptiveDeltaStateUpdate[%d] = %v, want %v", idx, adOut[idx], want)
			}
		}
	}

	// 4. DLoopStageConfidence (SumLogProb, MeanLogProb, ProductProb + empty rejection)
	dloopProbs := []float32{0.9, 0.8, 0.5}
	wantSum := float32(math.Log(0.9) + math.Log(0.8) + math.Log(0.5))
	wantMean := wantSum / 3.0
	wantProd := float32(0.9 * 0.8 * 0.5)

	sumScore, err := DLoopStageConfidence(dloopProbs, DLoopSumLogProb)
	if err != nil || !almostEqualF32(sumScore, wantSum, 1e-5) {
		t.Fatalf("DLoopStageConfidence(SumLogProb) = (%v, %v), want %v", sumScore, err, wantSum)
	}
	meanScore, err := DLoopStageConfidence(dloopProbs, DLoopMeanLogProb)
	if err != nil || !almostEqualF32(meanScore, wantMean, 1e-5) {
		t.Fatalf("DLoopStageConfidence(MeanLogProb) = (%v, %v), want %v", meanScore, err, wantMean)
	}
	prodScore, err := DLoopStageConfidence(dloopProbs, DLoopProductProb)
	if err != nil || !almostEqualF32(prodScore, wantProd, 1e-5) {
		t.Fatalf("DLoopStageConfidence(ProductProb) = (%v, %v), want %v", prodScore, err, wantProd)
	}
	if _, err := DLoopStageConfidence([]float32{}, DLoopSumLogProb); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("DLoopStageConfidence(empty) err = %v, want ErrInvalidArg", err)
	}
	if _, err := DLoopStageConfidence(nil, DLoopSumLogProb); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("DLoopStageConfidence(nil) err = %v, want ErrInvalidArg", err)
	}
	if _, err := DLoopStageConfidence(dloopProbs, DLoopConfidenceMetric(99)); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("DLoopStageConfidence(unknown metric) err = %v, want ErrInvalidArg", err)
	}
	if _, err := DLoopStageConfidence([]float32{0.9, float32(math.NaN())}, DLoopSumLogProb); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("DLoopStageConfidence(NaN) err = %v, want ErrNonFinite", err)
	}

	// 5. RecurrentKvEffectiveSlots (PerLoop(4) == 4, LastLoop(4) == 1, 0 & negative errors)
	if slots, err := RecurrentKvEffectiveSlots(RecurrentKvPerLoop, 4); err != nil || slots != 4 {
		t.Fatalf("RecurrentKvEffectiveSlots(PerLoop, 4) = (%d, %v), want (4, nil)", slots, err)
	}
	if slots, err := RecurrentKvEffectiveSlots(RecurrentKvLastLoop, 4); err != nil || slots != 1 {
		t.Fatalf("RecurrentKvEffectiveSlots(LastLoop, 4) = (%d, %v), want (1, nil)", slots, err)
	}
	if _, err := RecurrentKvEffectiveSlots(RecurrentKvPerLoop, 0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("RecurrentKvEffectiveSlots(PerLoop, 0) err = %v, want ErrInvalidArg", err)
	}
	if _, err := RecurrentKvEffectiveSlots(RecurrentKvLastLoop, 0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("RecurrentKvEffectiveSlots(LastLoop, 0) err = %v, want ErrInvalidArg", err)
	}
	if _, err := RecurrentKvEffectiveSlots(RecurrentKvLastLoop, -1); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("RecurrentKvEffectiveSlots(LastLoop, -1) err = %v, want ErrInvalidArg", err)
	}
	if _, err := RecurrentKvEffectiveSlots(RecurrentKvCacheMode(99), 4); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("RecurrentKvEffectiveSlots(unknown mode, 4) err = %v, want ErrInvalidArg", err)
	}

	// 6. DepthDistillationStep + C POD layout size == 56
	if sz := depthDistillationResultCSizeof(); sz != 56 {
		t.Fatalf("sizeof(C.SynopDepthDistillationResult) = %d, want 56", sz)
	}

	sLogits := []float64{1.3, -0.5, 0.8, -0.9}
	tLogits := []float64{0.6, 0.9, -0.4, -0.2}
	aLogits := []float64{0.2, 0.1, 0.4, -0.3}

	// Identical student & teacher logits -> KLLoss == 0, SelfSpecAcceptProb == 1.0, Top1Match == true
	idGrad, idRes, err := DepthDistillationStep(
		sLogits, sLogits, nil, -1, 1, 2, 4, 1.5,
		DepthDistillLadder, DepthDistillForwardKL, 1.0, 0.0, 0.0,
	)
	if err != nil {
		t.Fatalf("DepthDistillationStep(identical): %v", err)
	}
	if len(idGrad) != len(sLogits) ||
		!almostEqualF64(idRes.KLLoss, 0.0, 1e-12) ||
		!almostEqualF64(idRes.SelfSpecAcceptProb, 1.0, 1e-12) ||
		!idRes.TeacherStudentTop1Match ||
		idRes.StudentDepth != 1 || idRes.TeacherDepth != 2 {
		t.Fatalf("unexpected identical DepthDistillationStep result: %+v", idRes)
	}

	// Divergent logits across Ladder + ForwardKL and TopTeacher + JensenShannon (plus finite-diff check)
	type distillCase struct {
		name         string
		cfg          DepthDistillationConfig
		studentDepth uint32
		teacherDepth uint32
	}
	cases := []distillCase{
		{
			name: "Ladder+ForwardKL",
			cfg: DepthDistillationConfig{
				MaxLoops:       4,
				Temperature:    1.25,
				Mode:           DepthDistillLadder,
				Divergence:     DepthDistillForwardKL,
				KLWeight:       1.0,
				CEWeight:       0.3,
				AnchorKLWeight: 0.2,
			},
			studentDepth: 1,
			teacherDepth: 2,
		},
		{
			name: "TopTeacher+JensenShannon",
			cfg: DepthDistillationConfig{
				MaxLoops:       4,
				Temperature:    1.25,
				Mode:           DepthDistillTopTeacher,
				Divergence:     DepthDistillJensenShannon,
				KLWeight:       1.0,
				CEWeight:       0.3,
				AnchorKLWeight: 0.2,
			},
			studentDepth: 2,
			teacherDepth: 4,
		},
		{
			name: "TopTeacher+ReverseKL",
			cfg: DepthDistillationConfig{
				MaxLoops:       4,
				Temperature:    1.25,
				Mode:           DepthDistillTopTeacher,
				Divergence:     DepthDistillReverseKL,
				KLWeight:       1.0,
				CEWeight:       0.3,
				AnchorKLWeight: 0.2,
			},
			studentDepth: 2,
			teacherDepth: 4,
		},
		{
			name: "TopTeacher+SkewKL",
			cfg: DepthDistillationConfig{
				MaxLoops:       4,
				Temperature:    1.25,
				Mode:           DepthDistillTopTeacher,
				Divergence:     DepthDistillSkewKL,
				KLWeight:       1.0,
				CEWeight:       0.3,
				AnchorKLWeight: 0.2,
			},
			studentDepth: 2,
			teacherDepth: 4,
		},
	}

	const distillEps = 1e-6
	for _, tc := range cases {
		dGrad, res, err := tc.cfg.Step(sLogits, tLogits, aLogits, 2, tc.studentDepth, tc.teacherDepth)
		if err != nil {
			t.Fatalf("DepthDistillationStep(%s): %v", tc.name, err)
		}
		if res.StudentDepth != tc.studentDepth || res.TeacherDepth != tc.teacherDepth || res.TeacherStudentTop1Match {
			t.Fatalf("%s unexpected metadata: %+v", tc.name, res)
		}
		if !(res.SelfSpecAcceptProb > 0.0 && res.SelfSpecAcceptProb < 1.0) {
			t.Fatalf("%s SelfSpecAcceptProb = %v, want in (0, 1)", tc.name, res.SelfSpecAcceptProb)
		}
		wantTotal := tc.cfg.KLWeight*res.KLLoss + tc.cfg.CEWeight*res.CELoss + tc.cfg.AnchorKLWeight*res.AnchorKLLoss
		if !almostEqualF64(res.TotalLoss, wantTotal, 1e-12) {
			t.Fatalf("%s TotalLoss = %v, want %v", tc.name, res.TotalLoss, wantTotal)
		}
		nonZeroGrad := false
		for k, g := range dGrad {
			if math.IsNaN(g) || math.IsInf(g, 0) {
				t.Fatalf("%s non-finite grad[%d] = %v", tc.name, k, g)
			}
			if math.Abs(g) > 1e-6 {
				nonZeroGrad = true
			}
			sp := append([]float64(nil), sLogits...)
			sm := append([]float64(nil), sLogits...)
			sp[k] += distillEps
			sm[k] -= distillEps
			_, rp, err := tc.cfg.Step(sp, tLogits, aLogits, 2, tc.studentDepth, tc.teacherDepth)
			if err != nil {
				t.Fatalf("%s fd +eps: %v", tc.name, err)
			}
			_, rm, err := tc.cfg.Step(sm, tLogits, aLogits, 2, tc.studentDepth, tc.teacherDepth)
			if err != nil {
				t.Fatalf("%s fd -eps: %v", tc.name, err)
			}
			fd := (rp.TotalLoss - rm.TotalLoss) / (2.0 * distillEps)
			if !almostEqualF64(g, fd, 1e-6) {
				t.Fatalf("%s dGrad[%d] = %.8f != fd = %.8f", tc.name, k, g, fd)
			}
		}
		if !nonZeroGrad {
			t.Fatalf("%s expected non-zero gradients, got %v", tc.name, dGrad)
		}
	}

	// Target token & slice validation
	if _, _, err := DepthDistillationStep(sLogits, tLogits, nil, -2, 1, 2, 4, 1.0, DepthDistillLadder, DepthDistillForwardKL, 1.0, 0.0, 0.0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("DepthDistillationStep(target=-2) err = %v, want ErrInvalidArg", err)
	}
	if _, _, err := DepthDistillationStep(sLogits, tLogits, nil, 4, 1, 2, 4, 1.0, DepthDistillLadder, DepthDistillForwardKL, 1.0, 0.0, 0.0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("DepthDistillationStep(target=4) err = %v, want ErrInvalidArg", err)
	}
	if _, _, err := DepthDistillationStep(nil, tLogits, nil, -1, 1, 2, 4, 1.0, DepthDistillLadder, DepthDistillForwardKL, 1.0, 0.0, 0.0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("DepthDistillationStep(empty student) err = %v, want ErrInvalidArg", err)
	}
}
