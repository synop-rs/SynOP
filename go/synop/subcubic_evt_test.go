package synop

import (
	"errors"
	"math"
	"testing"
)

func scPseudoVec(length int, seed uint64, scale float32) []float32 {
	s := seed*6364136223846793005 + 1
	out := make([]float32, length)
	for i := 0; i < length; i++ {
		s = s*6364136223846793005 + 1442695040888963407
		u := float32(s>>33) / float32(uint64(1)<<31)
		out[i] = (u - 0.5) * 2.0 * scale
	}
	return out
}

func scSiluF32(x float32) float32 {
	return float32(float64(x) / (1.0 + math.Exp(-float64(x))))
}

func TestSubCubicEvtPodLayoutAndConstants(t *testing.T) {
	sizes, aligns := subCubicEvtCPodLayout()
	want := [2]struct {
		name  string
		size  uintptr
		align uintptr
	}{
		{"SynopSubCubicConfig", 40, 8},
		{"SynopSubCubicPlanResult", 32, 8},
	}
	for i, w := range want {
		if sizes[i] != w.size {
			t.Fatalf("sizeof(C.%s) = %d, want %d", w.name, sizes[i], w.size)
		}
		if aligns[i] != w.align {
			t.Fatalf("alignof(C.%s) = %d, want %d", w.name, aligns[i], w.align)
		}
	}

	if EvtActNone != 0 || EvtActRelu != 1 || EvtActGelu != 2 || EvtActSilu != 3 || EvtActSwiGluInterleaved != 4 {
		t.Fatalf("unexpected EvtActivationKind constants: %d %d %d %d %d",
			EvtActNone, EvtActRelu, EvtActGelu, EvtActSilu, EvtActSwiGluInterleaved)
	}
	if SubCubicRecursionAuto != -1 || SubCubicRecursionCubic != 0 || SubCubicRecursionSw1 != 1 || SubCubicRecursionSw2 != 2 {
		t.Fatalf("unexpected SubCubicRecursionMode constants: %d %d %d %d",
			SubCubicRecursionAuto, SubCubicRecursionCubic, SubCubicRecursionSw1, SubCubicRecursionSw2)
	}
	if SubCubicPrecisionFp32 != 0 || SubCubicPrecisionBf16 != 1 ||
		SubCubicPrecisionFp8E4m3Bf16Out != 2 || SubCubicPrecisionFp4E2m1Bf16Out != 3 {
		t.Fatalf("unexpected SubCubicPrecisionMode constants: %d %d %d %d",
			SubCubicPrecisionFp32, SubCubicPrecisionBf16,
			SubCubicPrecisionFp8E4m3Bf16Out, SubCubicPrecisionFp4E2m1Bf16Out)
	}

	defCfg := DefaultSubCubicConfig()
	if defCfg.RecursionMode != SubCubicRecursionAuto ||
		defCfg.PrecisionMode != SubCubicPrecisionFp32 ||
		defCfg.CubicCutoffMinDim != 256 ||
		defCfg.Sw2MinDim != 2048 ||
		defCfg.Seed != 0x517CC1B727220A95 ||
		defCfg.EnablePermutation {
		t.Fatalf("unexpected DefaultSubCubicConfig(): %+v", defCfg)
	}
}

func TestCuteSwizzleOffset(t *testing.T) {
	atoms := [][3]uint32{
		{3, 3, 3},
		{3, 4, 3},
		{3, 2, 3},
		{0, 0, 0},
	}
	for _, atom := range atoms {
		b, m, s := atom[0], atom[1], atom[2]
		for off := uint64(0); off < 256; off++ {
			once, err := CuteSwizzleOffset(b, m, s, off)
			if err != nil {
				t.Fatalf("CuteSwizzleOffset(%d,%d,%d,%d): %v", b, m, s, off, err)
			}
			twice, err := CuteSwizzleOffset(b, m, s, once)
			if err != nil {
				t.Fatalf("CuteSwizzleOffset(%d,%d,%d,%d) inverse: %v", b, m, s, once, err)
			}
			if twice != off {
				t.Fatalf("Swizzle<%d,%d,%d> not involutive at %d: once=%d twice=%d", b, m, s, off, once, twice)
			}
			if b == 0 && once != off {
				t.Fatalf("identity Swizzle<0,0,0>(%d) = %d, want %d", off, once, off)
			}
		}
	}

	// Verify exact Swizzle<3,3,3> XOR bit mapping & bijection over [0, 512)
	swz64, err := CuteSwizzleOffset(3, 3, 3, 64)
	if err != nil {
		t.Fatalf("CuteSwizzleOffset(3,3,3,64): %v", err)
	}
	if swz64 != 72 {
		t.Fatalf("Swizzle<3,3,3>(64) = %d, want 72", swz64)
	}
	seen := make([]bool, 512)
	for off := uint64(0); off < 512; off++ {
		got, err := CuteSwizzleOffset(3, 3, 3, off)
		if err != nil {
			t.Fatalf("CuteSwizzleOffset(3,3,3,%d): %v", off, err)
		}
		if got >= 512 || seen[got] {
			t.Fatalf("Swizzle<3,3,3> failed bijection over [0,512) at %d -> %d", off, got)
		}
		seen[got] = true
	}

	// Error paths: sShift < bBits and bit-width overflow
	if _, err := CuteSwizzleOffset(3, 3, 2, 42); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("CuteSwizzleOffset(3,3,2) err = %v, want ErrInvalidArg", err)
	}
	if _, err := CuteSwizzleOffset(32, 32, 32, 0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("CuteSwizzleOffset(32,32,32) err = %v, want ErrInvalidArg", err)
	}
}

func TestEvtMatmul(t *testing.T) {
	const (
		m = 17
		k = 13
		n = 16
	)
	av := scPseudoVec(m*k, 11, 0.5)
	bv := scPseudoVec(k*n, 12, 0.5)
	biasV := scPseudoVec(n, 13, 0.25)
	resV := scPseudoVec(m*n, 14, 0.5)

	a, err := NewTensorFromFloat32(av, []int64{m, k})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(a): %v", err)
	}
	defer a.Close()
	b, err := NewTensorFromFloat32(bv, []int64{k, n})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(b): %v", err)
	}
	defer b.Close()
	bias, err := NewTensorFromFloat32(biasV, []int64{n})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(bias): %v", err)
	}
	defer bias.Close()
	res, err := NewTensorFromFloat32(resV, []int64{m, n})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(res): %v", err)
	}
	defer res.Close()

	refMMT, err := a.Matmul(b, false)
	if err != nil {
		t.Fatalf("a.Matmul(b, false): %v", err)
	}
	defer refMMT.Close()
	mm, err := refMMT.ToFloat32()
	if err != nil {
		t.Fatalf("refMMT.ToFloat32: %v", err)
	}

	// 1. alpha*AB + beta*residual + bias -> SiLU
	evtOut, err := EvtMatmul(a, b, false, bias, res, 0.75, 1.25, EvtActSilu, false)
	if err != nil {
		t.Fatalf("EvtMatmul(SiLU): %v", err)
	}
	defer evtOut.Close()
	evtVals, err := evtOut.ToFloat32()
	if err != nil {
		t.Fatalf("evtOut.ToFloat32: %v", err)
	}
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			idx := i*n + j
			want := scSiluF32(0.75*mm[idx] + 1.25*resV[idx] + biasV[j])
			if !almostEqualF32(evtVals[idx], want, 1e-5) {
				t.Fatalf("EvtMatmul(SiLU)[%d,%d] = %v, want %v", i, j, evtVals[idx], want)
			}
		}
	}

	// 2. transposeB == true + bias + ReLU (residual == nil)
	btData := make([]float32, n*k)
	for row := 0; row < k; row++ {
		for col := 0; col < n; col++ {
			btData[col*k+row] = bv[row*n+col]
		}
	}
	bt, err := NewTensorFromFloat32(btData, []int64{n, k})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(bt): %v", err)
	}
	defer bt.Close()
	evtRelu, err := EvtMatmul(a, bt, true, bias, nil, 1.0, 0.0, EvtActRelu, false)
	if err != nil {
		t.Fatalf("EvtMatmul(transposeB, ReLU): %v", err)
	}
	defer evtRelu.Close()
	reluVals, err := evtRelu.ToFloat32()
	if err != nil {
		t.Fatalf("evtRelu.ToFloat32: %v", err)
	}
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			idx := i*n + j
			want := mm[idx] + biasV[j]
			if want < 0 {
				want = 0
			}
			if !almostEqualF32(reluVals[idx], want, 1e-5) {
				t.Fatalf("EvtMatmul(transposeB, ReLU)[%d,%d] = %v, want %v", i, j, reluVals[idx], want)
			}
		}
	}

	// 3. SwiGluInterleaved (halves N: 16 -> 8)
	evtSw, err := EvtMatmul(a, b, false, nil, nil, 1.0, 0.0, EvtActSwiGluInterleaved, false)
	if err != nil {
		t.Fatalf("EvtMatmul(SwiGluInterleaved): %v", err)
	}
	defer evtSw.Close()
	swShape, err := evtSw.Shape()
	if err != nil || len(swShape) != 2 || swShape[0] != m || swShape[1] != n/2 {
		t.Fatalf("EvtMatmul(SwiGluInterleaved) shape = (%v, %v), want [%d %d]", swShape, err, m, n/2)
	}
	swVals, err := evtSw.ToFloat32()
	if err != nil {
		t.Fatalf("evtSw.ToFloat32: %v", err)
	}
	for i := 0; i < m; i++ {
		for j := 0; j < n/2; j++ {
			up := mm[i*n+2*j]
			gate := mm[i*n+2*j+1]
			want := scSiluF32(gate) * up
			if !almostEqualF32(swVals[i*(n/2)+j], want, 1e-5) {
				t.Fatalf("EvtMatmul(SwiGluInterleaved)[%d,%d] = %v, want %v", i, j, swVals[i*(n/2)+j], want)
			}
		}
	}

	// 4. roundBf16 == true -> low 16 bits of every output float32 must be zero
	evtBf16, err := EvtMatmul(a, b, false, nil, nil, 1.0, 0.0, EvtActGelu, true)
	if err != nil {
		t.Fatalf("EvtMatmul(GeLU, roundBf16): %v", err)
	}
	defer evtBf16.Close()
	bf16Vals, err := evtBf16.ToFloat32()
	if err != nil {
		t.Fatalf("evtBf16.ToFloat32: %v", err)
	}
	for i, val := range bf16Vals {
		if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
			t.Fatalf("EvtMatmul(roundBf16)[%d] non-finite: %v", i, val)
		}
		if (math.Float32bits(val) & 0xFFFF) != 0 {
			t.Fatalf("EvtMatmul(roundBf16)[%d] = 0x%08x has non-zero low 16 bits", i, math.Float32bits(val))
		}
	}

	// 5. Error paths
	if _, err := EvtMatmul(nil, b, false, nil, nil, 1.0, 0.0, EvtActNone, false); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("EvtMatmul(nil a) err = %v, want ErrNullPointer", err)
	}
	if _, err := EvtMatmul(a, nil, false, nil, nil, 1.0, 0.0, EvtActNone, false); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("EvtMatmul(nil b) err = %v, want ErrNullPointer", err)
	}
	closedBias, _ := NewTensorFromFloat32(biasV, []int64{n})
	_ = closedBias.Close()
	if _, err := EvtMatmul(a, b, false, closedBias, nil, 1.0, 0.0, EvtActNone, false); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("EvtMatmul(closed bias) err = %v, want ErrNullPointer", err)
	}
	if _, err := EvtMatmul(a, b, false, nil, nil, float32(math.NaN()), 0.0, EvtActNone, false); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("EvtMatmul(NaN alpha) err = %v, want ErrNonFinite", err)
	}
	if _, err := EvtMatmul(a, b, false, nil, nil, 1.0, float32(math.Inf(1)), EvtActNone, false); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("EvtMatmul(Inf beta) err = %v, want ErrNonFinite", err)
	}
	if _, err := EvtMatmul(a, b, false, nil, nil, 1.0, 0.0, EvtActivationKind(99), false); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("EvtMatmul(bad act) err = %v, want ErrInvalidArg", err)
	}
}

func TestSubCubicSelectPlan(t *testing.T) {
	// 1. Small matrix -> Cubic fallback with nil cfg == DefaultSubCubicConfig()
	pCubic, err := SubCubicSelectPlan(128, 512, 512, nil)
	if err != nil {
		t.Fatalf("SubCubicSelectPlan(cubic, nil): %v", err)
	}
	if pCubic.RecursionMode != SubCubicRecursionCubic ||
		pCubic.SubGemmCount != 1 ||
		pCubic.K1KernelCount != 0 ||
		pCubic.K4KernelCount != 0 ||
		!almostEqualF64(pCubic.TheoreticalFlopRatio, 1.0, 1e-12) ||
		pCubic.PrecisionMode != SubCubicPrecisionFp32 ||
		pCubic.PreservesBf16Output {
		t.Fatalf("unexpected cubic plan: %+v", pCubic)
	}
	defCfg := DefaultSubCubicConfig()
	pCubicDef, err := SubCubicSelectPlan(128, 512, 512, &defCfg)
	if err != nil {
		t.Fatalf("SubCubicSelectPlan(cubic, default): %v", err)
	}
	if pCubicDef != pCubic {
		t.Fatalf("nil cfg plan (%+v) != DefaultSubCubicConfig plan (%+v)", pCubic, pCubicDef)
	}

	// 2. Medium matrix -> SW-Level 1 (7 sub-GEMMs, 1 K1, 6 K4, 7/8 = 0.875 FLOP ratio)
	pSw1, err := SubCubicSelectPlan(512, 1024, 512, nil)
	if err != nil {
		t.Fatalf("SubCubicSelectPlan(sw1): %v", err)
	}
	if pSw1.RecursionMode != SubCubicRecursionSw1 ||
		pSw1.SubGemmCount != 7 ||
		pSw1.K1KernelCount != 1 ||
		pSw1.K4KernelCount != 6 ||
		!almostEqualF64(pSw1.TheoreticalFlopRatio, 0.875, 1e-12) {
		t.Fatalf("unexpected sw1 plan: %+v", pSw1)
	}

	// 3. Large matrix + FP8 E4M3 BF16-out -> SW-Level 2 (49 sub-GEMMs, 8 K1, 48 K4, 49/64 = 0.765625)
	fp8Cfg := SubCubicConfig{
		RecursionMode:     SubCubicRecursionAuto,
		PrecisionMode:     SubCubicPrecisionFp8E4m3Bf16Out,
		CubicCutoffMinDim: 256,
		Sw2MinDim:         2048,
		Seed:              42,
		EnablePermutation: true,
	}
	pSw2, err := SubCubicSelectPlan(2048, 2048, 2048, &fp8Cfg)
	if err != nil {
		t.Fatalf("SubCubicSelectPlan(sw2, fp8): %v", err)
	}
	if pSw2.RecursionMode != SubCubicRecursionSw2 ||
		pSw2.SubGemmCount != 49 ||
		pSw2.K1KernelCount != 8 ||
		pSw2.K4KernelCount != 48 ||
		!almostEqualF64(pSw2.TheoreticalFlopRatio, 0.765625, 1e-12) ||
		pSw2.PrecisionMode != SubCubicPrecisionFp8E4m3Bf16Out ||
		!pSw2.PreservesBf16Output {
		t.Fatalf("unexpected sw2 plan: %+v", pSw2)
	}

	// 4. Error paths
	if _, err := SubCubicSelectPlan(0, 64, 64, nil); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SubCubicSelectPlan(m=0) err = %v, want ErrInvalidArg", err)
	}
	badRec := DefaultSubCubicConfig()
	badRec.RecursionMode = SubCubicRecursionMode(7)
	if _, err := SubCubicSelectPlan(64, 64, 64, &badRec); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SubCubicSelectPlan(bad recursion) err = %v, want ErrInvalidArg", err)
	}
	badPrec := DefaultSubCubicConfig()
	badPrec.PrecisionMode = SubCubicPrecisionMode(9)
	if _, err := SubCubicSelectPlan(64, 64, 64, &badPrec); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SubCubicSelectPlan(bad precision) err = %v, want ErrInvalidArg", err)
	}
}

func TestSubCubicMatmulAndSwigluFused(t *testing.T) {
	const (
		m   = 17
		k   = 13
		n   = 16
		dFF = 11
	)
	av := scPseudoVec(m*k, 11, 0.5)
	bv := scPseudoVec(k*n, 12, 0.5)
	wUpV := scPseudoVec(k*dFF, 21, 0.5)
	wGateV := scPseudoVec(k*dFF, 22, 0.5)

	a, err := NewTensorFromFloat32(av, []int64{m, k})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(a): %v", err)
	}
	defer a.Close()
	b, err := NewTensorFromFloat32(bv, []int64{k, n})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(b): %v", err)
	}
	defer b.Close()
	wUp, err := NewTensorFromFloat32(wUpV, []int64{k, dFF})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(wUp): %v", err)
	}
	defer wUp.Close()
	wGate, err := NewTensorFromFloat32(wGateV, []int64{k, dFF})
	if err != nil {
		t.Fatalf("NewTensorFromFloat32(wGate): %v", err)
	}
	defer wGate.Close()

	refMMT, err := a.Matmul(b, false)
	if err != nil {
		t.Fatalf("a.Matmul(b, false): %v", err)
	}
	defer refMMT.Close()
	refMM, err := refMMT.ToFloat32()
	if err != nil {
		t.Fatalf("refMMT.ToFloat32: %v", err)
	}

	// 1. SubCubicMatmul with nil config (default)
	scDef, err := SubCubicMatmul(a, b, nil)
	if err != nil {
		t.Fatalf("SubCubicMatmul(nil cfg): %v", err)
	}
	defer scDef.Close()
	scDefVals, err := scDef.ToFloat32()
	if err != nil {
		t.Fatalf("scDef.ToFloat32: %v", err)
	}
	for i := range refMM {
		if !almostEqualF32(scDefVals[i], refMM[i], 1e-4) {
			t.Fatalf("SubCubicMatmul(default)[%d] = %v, want %v", i, scDefVals[i], refMM[i])
		}
	}

	// 2. SubCubicMatmul with SW-Level 1 + quadrant permutation in FP32
	sw1Cfg := SubCubicConfig{
		RecursionMode:     SubCubicRecursionSw1,
		PrecisionMode:     SubCubicPrecisionFp32,
		CubicCutoffMinDim: 2,
		Sw2MinDim:         2048,
		Seed:              123,
		EnablePermutation: true,
	}
	scSw1, err := SubCubicMatmul(a, b, &sw1Cfg)
	if err != nil {
		t.Fatalf("SubCubicMatmul(sw1): %v", err)
	}
	defer scSw1.Close()
	scSw1Vals, err := scSw1.ToFloat32()
	if err != nil {
		t.Fatalf("scSw1.ToFloat32: %v", err)
	}
	for i := range refMM {
		if !almostEqualF32(scSw1Vals[i], refMM[i], 1e-4) {
			t.Fatalf("SubCubicMatmul(sw1)[%d] = %v, want %v", i, scSw1Vals[i], refMM[i])
		}
	}

	// 3. SubCubicMatmul with SW-Level 2 in FP32
	sw2Cfg := SubCubicConfig{
		RecursionMode:     SubCubicRecursionSw2,
		PrecisionMode:     SubCubicPrecisionFp32,
		CubicCutoffMinDim: 2,
		Sw2MinDim:         4,
		Seed:              456,
		EnablePermutation: false,
	}
	scSw2, err := SubCubicMatmul(a, b, &sw2Cfg)
	if err != nil {
		t.Fatalf("SubCubicMatmul(sw2): %v", err)
	}
	defer scSw2.Close()
	scSw2Vals, err := scSw2.ToFloat32()
	if err != nil {
		t.Fatalf("scSw2.ToFloat32: %v", err)
	}
	for i := range refMM {
		if !almostEqualF32(scSw2Vals[i], refMM[i], 1e-4) {
			t.Fatalf("SubCubicMatmul(sw2)[%d] = %v, want %v", i, scSw2Vals[i], refMM[i])
		}
	}

	// 4. Low-precision BF16 & FP8 E4M3 modes preserve BF16 outputs and high cosine accuracy
	bf16Cfg := SubCubicConfig{
		RecursionMode:     SubCubicRecursionSw1,
		PrecisionMode:     SubCubicPrecisionBf16,
		CubicCutoffMinDim: 2,
		Sw2MinDim:         2048,
		Seed:              789,
		EnablePermutation: true,
	}
	scBf16, err := SubCubicMatmul(a, b, &bf16Cfg)
	if err != nil {
		t.Fatalf("SubCubicMatmul(bf16): %v", err)
	}
	defer scBf16.Close()
	scBf16Vals, err := scBf16.ToFloat32()
	if err != nil {
		t.Fatalf("scBf16.ToFloat32: %v", err)
	}
	if sim := cosineSimF32(scBf16Vals, refMM); sim < 0.99 {
		t.Fatalf("SubCubicMatmul(bf16) cosine sim = %.6f, want >= 0.99", sim)
	}

	// 5. SubCubicMatmulSwigluFused (SW-Level 1 + permutation) vs silu(x @ wGate) * (x @ wUp)
	fusedT, err := SubCubicMatmulSwigluFused(a, wUp, wGate, &sw1Cfg)
	if err != nil {
		t.Fatalf("SubCubicMatmulSwigluFused(sw1): %v", err)
	}
	defer fusedT.Close()
	fusedShape, err := fusedT.Shape()
	if err != nil || len(fusedShape) != 2 || fusedShape[0] != m || fusedShape[1] != dFF {
		t.Fatalf("SubCubicMatmulSwigluFused shape = (%v, %v), want [%d %d]", fusedShape, err, m, dFF)
	}
	fusedVals, err := fusedT.ToFloat32()
	if err != nil {
		t.Fatalf("fusedT.ToFloat32: %v", err)
	}

	refUpT, err := a.Matmul(wUp, false)
	if err != nil {
		t.Fatalf("a.Matmul(wUp): %v", err)
	}
	defer refUpT.Close()
	refGateT, err := a.Matmul(wGate, false)
	if err != nil {
		t.Fatalf("a.Matmul(wGate): %v", err)
	}
	defer refGateT.Close()
	refUp, _ := refUpT.ToFloat32()
	refGate, _ := refGateT.ToFloat32()
	for i := 0; i < m*dFF; i++ {
		want := scSiluF32(refGate[i]) * refUp[i]
		if !almostEqualF32(fusedVals[i], want, 1e-4) {
			t.Fatalf("SubCubicMatmulSwigluFused[%d] = %v, want %v", i, fusedVals[i], want)
		}
	}

	// Also exercise nil cfg path for SubCubicMatmulSwigluFused
	fusedDefT, err := SubCubicMatmulSwigluFused(a, wUp, wGate, nil)
	if err != nil {
		t.Fatalf("SubCubicMatmulSwigluFused(nil cfg): %v", err)
	}
	defer fusedDefT.Close()
	fusedDefVals, err := fusedDefT.ToFloat32()
	if err != nil {
		t.Fatalf("fusedDefT.ToFloat32: %v", err)
	}
	for i := 0; i < m*dFF; i++ {
		want := scSiluF32(refGate[i]) * refUp[i]
		if !almostEqualF32(fusedDefVals[i], want, 1e-4) {
			t.Fatalf("SubCubicMatmulSwigluFused(nil cfg)[%d] = %v, want %v", i, fusedDefVals[i], want)
		}
	}

	// 6. Error paths
	if _, err := SubCubicMatmul(nil, b, nil); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("SubCubicMatmul(nil a) err = %v, want ErrNullPointer", err)
	}
	if _, err := SubCubicMatmul(a, nil, nil); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("SubCubicMatmul(nil b) err = %v, want ErrNullPointer", err)
	}
	if _, err := SubCubicMatmulSwigluFused(nil, wUp, wGate, nil); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("SubCubicMatmulSwigluFused(nil x) err = %v, want ErrNullPointer", err)
	}
	if _, err := SubCubicMatmulSwigluFused(a, nil, wGate, nil); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("SubCubicMatmulSwigluFused(nil wUp) err = %v, want ErrNullPointer", err)
	}
	if _, err := SubCubicMatmulSwigluFused(a, wUp, nil, nil); !errors.Is(err, ErrNullPointer) {
		t.Fatalf("SubCubicMatmulSwigluFused(nil wGate) err = %v, want ErrNullPointer", err)
	}
	badCfg := DefaultSubCubicConfig()
	badCfg.PrecisionMode = SubCubicPrecisionMode(42)
	if _, err := SubCubicMatmul(a, b, &badCfg); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SubCubicMatmul(bad precision) err = %v, want ErrInvalidArg", err)
	}
}

func TestSubCubicDyadicEvictionOrder(t *testing.T) {
	// 1. Empty numGroups == 0 -> empty slice, nil pointer passed cleanly across cgo
	empty, err := SubCubicDyadicEvictionOrder(0)
	if err != nil {
		t.Fatalf("SubCubicDyadicEvictionOrder(0): %v", err)
	}
	if len(empty) != 0 {
		t.Fatalf("SubCubicDyadicEvictionOrder(0) = %v, want empty", empty)
	}

	// 2. Single group numGroups == 1 -> [0]
	one, err := SubCubicDyadicEvictionOrder(1)
	if err != nil {
		t.Fatalf("SubCubicDyadicEvictionOrder(1): %v", err)
	}
	if len(one) != 1 || one[0] != 0 {
		t.Fatalf("SubCubicDyadicEvictionOrder(1) = %v, want [0]", one)
	}

	// 3. Exact BFS dyadic binary-partition eviction order for numGroups == 8
	order8, err := SubCubicDyadicEvictionOrder(8)
	if err != nil {
		t.Fatalf("SubCubicDyadicEvictionOrder(8): %v", err)
	}
	want8 := []uint64{4, 2, 6, 1, 3, 5, 7, 0}
	if len(order8) != len(want8) {
		t.Fatalf("len(SubCubicDyadicEvictionOrder(8)) = %d, want %d", len(order8), len(want8))
	}
	for i := range want8 {
		if order8[i] != want8[i] {
			t.Fatalf("SubCubicDyadicEvictionOrder(8)[%d] = %d, want %d (full=%v)", i, order8[i], want8[i], order8)
		}
	}

	// 4. Non-power-of-two numGroups == 13 is a complete permutation of [0, 13)
	order13, err := SubCubicDyadicEvictionOrder(13)
	if err != nil {
		t.Fatalf("SubCubicDyadicEvictionOrder(13): %v", err)
	}
	if len(order13) != 13 || order13[0] != 6 {
		t.Fatalf("unexpected SubCubicDyadicEvictionOrder(13): %v", order13)
	}
	seen := make([]bool, 13)
	for _, idx := range order13 {
		if idx >= 13 || seen[idx] {
			t.Fatalf("SubCubicDyadicEvictionOrder(13) is not a valid permutation: %v", order13)
		}
		seen[idx] = true
	}
}
