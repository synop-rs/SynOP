package synop

/*
#include "synop/synop_c.h"
*/
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// ============================================================================
// CuTe Swizzle, Composable EVT Matmul & SubCubic-LLM (arXiv:2612.40290)
// ============================================================================

// EvtActivationKind selects the epilogue activation fused into EvtMatmul.
type EvtActivationKind uint32

const (
	EvtActNone              EvtActivationKind = C.SYNOP_EVT_ACT_NONE
	EvtActRelu              EvtActivationKind = C.SYNOP_EVT_ACT_RELU
	EvtActGelu              EvtActivationKind = C.SYNOP_EVT_ACT_GELU
	EvtActSilu              EvtActivationKind = C.SYNOP_EVT_ACT_SILU
	EvtActSwiGluInterleaved EvtActivationKind = C.SYNOP_EVT_ACT_SWIGLU_INTERLEAVED
)

// SubCubicRecursionMode selects the Strassen-Winograd recursion depth for
// SubCubic-LLM (arXiv:2612.40290) plan selection and matrix multiplication.
type SubCubicRecursionMode int32

const (
	SubCubicRecursionAuto  SubCubicRecursionMode = C.SYNOP_SUBCUBIC_RECURSION_AUTO
	SubCubicRecursionCubic SubCubicRecursionMode = C.SYNOP_SUBCUBIC_RECURSION_CUBIC
	SubCubicRecursionSw1   SubCubicRecursionMode = C.SYNOP_SUBCUBIC_RECURSION_SW1
	SubCubicRecursionSw2   SubCubicRecursionMode = C.SYNOP_SUBCUBIC_RECURSION_SW2
)

// SubCubicPrecisionMode selects the low-precision error-control and BF16 output
// preservation policy for SubCubic-LLM GEMM execution.
type SubCubicPrecisionMode uint32

const (
	SubCubicPrecisionFp32           SubCubicPrecisionMode = C.SYNOP_SUBCUBIC_PRECISION_FP32
	SubCubicPrecisionBf16           SubCubicPrecisionMode = C.SYNOP_SUBCUBIC_PRECISION_BF16
	SubCubicPrecisionFp8E4m3Bf16Out SubCubicPrecisionMode = C.SYNOP_SUBCUBIC_PRECISION_FP8_E4M3_BF16_OUT
	SubCubicPrecisionFp4E2m1Bf16Out SubCubicPrecisionMode = C.SYNOP_SUBCUBIC_PRECISION_FP4_E2M1_BF16_OUT
)

// SubCubicConfig configures SubCubic-LLM (arXiv:2612.40290) Strassen-Winograd
// recursion depth, low-precision error control, dimension cutoffs, and optional
// energy-balanced quadrant permutation.
type SubCubicConfig struct {
	RecursionMode     SubCubicRecursionMode
	PrecisionMode     SubCubicPrecisionMode
	CubicCutoffMinDim uint64
	Sw2MinDim         uint64
	Seed              uint64
	EnablePermutation bool
}

// DefaultSubCubicConfig returns the default SubCubic-LLM configuration matching
// Rust SubCubicConfig::default().
func DefaultSubCubicConfig() SubCubicConfig {
	return SubCubicConfig{
		RecursionMode:     SubCubicRecursionAuto,
		PrecisionMode:     SubCubicPrecisionFp32,
		CubicCutoffMinDim: 256,
		Sw2MinDim:         2048,
		Seed:              0x517CC1B727220A95,
		EnablePermutation: false,
	}
}

// SubCubicPlanResult holds the selected Strassen-Winograd recursion depth,
// theoretical FLOP ratio, K1/K4 kernel launch counts, and precision policy
// returned by SubCubicSelectPlan.
type SubCubicPlanResult struct {
	TheoreticalFlopRatio float64
	RecursionMode        SubCubicRecursionMode
	SubGemmCount         uint32
	K1KernelCount        uint32
	K4KernelCount        uint32
	PrecisionMode        SubCubicPrecisionMode
	PreservesBf16Output  bool
}

func uint64ToSizeT(v uint64, field string) (C.size_t, error) {
	s := C.size_t(v)
	if uint64(s) != v {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("%s=%d exceeds platform size_t", field, v),
		}
	}
	return s, nil
}

func subCubicConfigToC(cfg *SubCubicConfig) (C.SynopSubCubicConfig, bool) {
	if cfg == nil {
		return C.SynopSubCubicConfig{}, false
	}
	return C.SynopSubCubicConfig{
		recursion_mode:       C.int32_t(cfg.RecursionMode),
		precision_mode:       C.uint32_t(cfg.PrecisionMode),
		cubic_cutoff_min_dim: C.uint64_t(cfg.CubicCutoffMinDim),
		sw2_min_dim:          C.uint64_t(cfg.Sw2MinDim),
		seed:                 C.uint64_t(cfg.Seed),
		enable_permutation:   boolToU8(cfg.EnablePermutation),
		_pad0:                [7]C.uint8_t{},
	}, true
}

// CuteSwizzleOffset evaluates the exact CuTe involutive XOR SMEM swizzle
// Swizzle<B, M, S> on offset.
func CuteSwizzleOffset(bBits, mBase, sShift uint32, offset uint64) (uint64, error) {
	cOffset, err := uint64ToSizeT(offset, "offset")
	if err != nil {
		return 0, err
	}
	var out C.size_t
	err = checkFFI(func() C.SynopStatus {
		return C.synop_cute_swizzle_offset(
			C.uint32_t(bBits),
			C.uint32_t(mBase),
			C.uint32_t(sShift),
			cOffset,
			&out,
		)
	})
	if err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// EvtMatmul executes a composable Epilogue Visitor Tree (EVT) matrix
// multiplication:
//
//	out = roundBf16?(act(alpha * (a @ op(b)) + beta * residual? + bias?))
//
// bias (optional 1D [N]) and residual (optional 2D [M, N]) may be nil.
// When act == EvtActSwiGluInterleaved, even/odd output columns are fused via
// silu(gate) * up and the output width halves to [M, N/2].
func EvtMatmul(
	a, b *Tensor,
	transposeB bool,
	bias, residual *Tensor,
	alpha, beta float32,
	act EvtActivationKind,
	roundBf16 bool,
) (*Tensor, error) {
	ha, err := a.handle()
	if err != nil {
		return nil, err
	}
	hb, err := b.handle()
	if err != nil {
		return nil, err
	}
	hBias, err := optionalTensorHandle(bias)
	if err != nil {
		return nil, err
	}
	hRes, err := optionalTensorHandle(residual)
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(a)
	defer runtime.KeepAlive(b)
	defer runtime.KeepAlive(bias)
	defer runtime.KeepAlive(residual)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_evt_matmul(
			ha,
			hb,
			boolToU8(transposeB),
			hBias,
			hRes,
			C.float(alpha),
			C.float(beta),
			C.uint32_t(act),
			boolToU8(roundBf16),
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// SubCubicSelectPlan selects the SubCubic-LLM Strassen-Winograd recursion depth,
// theoretical FLOP ratio, K1/K4 kernel launch counts, and BF16 output preservation
// policy for matrix dimensions (m, n, k). Pass cfg == nil to use Rust's default
// SubCubicConfig.
func SubCubicSelectPlan(m, n, k uint64, cfg *SubCubicConfig) (SubCubicPlanResult, error) {
	cm, err := uint64ToSizeT(m, "m")
	if err != nil {
		return SubCubicPlanResult{}, err
	}
	cn, err := uint64ToSizeT(n, "n")
	if err != nil {
		return SubCubicPlanResult{}, err
	}
	ck, err := uint64ToSizeT(k, "k")
	if err != nil {
		return SubCubicPlanResult{}, err
	}

	cCfg, hasCfg := subCubicConfigToC(cfg)
	var cfgPtr *C.SynopSubCubicConfig
	if hasCfg {
		cfgPtr = &cCfg
	}

	var raw C.SynopSubCubicPlanResult
	err = checkFFI(func() C.SynopStatus {
		return C.synop_subcubic_select_plan(cm, cn, ck, cfgPtr, &raw)
	})
	if err != nil {
		return SubCubicPlanResult{}, err
	}
	return SubCubicPlanResult{
		TheoreticalFlopRatio: float64(raw.theoretical_flop_ratio),
		RecursionMode:        SubCubicRecursionMode(int32(raw.recursion_mode)),
		SubGemmCount:         uint32(raw.sub_gemm_count),
		K1KernelCount:        uint32(raw.k1_kernel_count),
		K4KernelCount:        uint32(raw.k4_kernel_count),
		PrecisionMode:        SubCubicPrecisionMode(raw.precision_mode),
		PreservesBf16Output:  raw.preserves_bf16_output != 0,
	}, nil
}

// SubCubicMatmul computes C = a @ b using SubCubic-LLM (arXiv:2612.40290)
// 1/2-level Strassen-Winograd recursion, optional energy-balanced quadrant
// permutation, and low-precision BF16/FP8/FP4 error control.
// Pass cfg == nil to use Rust's default SubCubicConfig.
func SubCubicMatmul(a, b *Tensor, cfg *SubCubicConfig) (*Tensor, error) {
	ha, err := a.handle()
	if err != nil {
		return nil, err
	}
	hb, err := b.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(a)
	defer runtime.KeepAlive(b)

	cCfg, hasCfg := subCubicConfigToC(cfg)
	var cfgPtr *C.SynopSubCubicConfig
	if hasCfg {
		cfgPtr = &cCfg
	}

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_subcubic_matmul(ha, hb, cfgPtr, &rawOut)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// SubCubicMatmulSwigluFused packs wUp [K, D_ff] and wGate [K, D_ff] into
// column-interleaved [K, 2*D_ff] and computes fused SubCubic-LLM SwiGLU:
//
//	out[i, j] = silu((x @ wGate)[i, j]) * (x @ wUp)[i, j]
//
// without materializing [M, 2*D_ff]. Pass cfg == nil to use Rust's default
// SubCubicConfig.
func SubCubicMatmulSwigluFused(x, wUp, wGate *Tensor, cfg *SubCubicConfig) (*Tensor, error) {
	hx, err := x.handle()
	if err != nil {
		return nil, err
	}
	hUp, err := wUp.handle()
	if err != nil {
		return nil, err
	}
	hGate, err := wGate.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(x)
	defer runtime.KeepAlive(wUp)
	defer runtime.KeepAlive(wGate)

	cCfg, hasCfg := subCubicConfigToC(cfg)
	var cfgPtr *C.SynopSubCubicConfig
	if hasCfg {
		cfgPtr = &cCfg
	}

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_subcubic_matmul_swiglu_fused(hx, hUp, hGate, cfgPtr, &rawOut)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// SubCubicDyadicEvictionOrder returns the exact SubCubic-LLM dyadic
// binary-partition eviction order permutation over [0, numGroups).
func SubCubicDyadicEvictionOrder(numGroups uint64) ([]uint64, error) {
	cNumGroups, err := uint64ToSizeT(numGroups, "numGroups")
	if err != nil {
		return nil, err
	}
	if numGroups > uint64(math.MaxInt) {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("subcubic_dyadic_eviction_order numGroups=%d exceeds max Go slice length", numGroups),
		}
	}

	var rawOrder []C.size_t
	if numGroups > 0 {
		rawOrder = make([]C.size_t, int(numGroups))
	}
	var outLen C.size_t
	err = checkFFI(func() C.SynopStatus {
		return C.synop_subcubic_dyadic_eviction_order(
			cNumGroups,
			sizeTPtr(rawOrder),
			C.size_t(len(rawOrder)),
			&outLen,
		)
	})
	if err != nil {
		return nil, err
	}

	n := int(outLen)
	if n > len(rawOrder) {
		n = len(rawOrder)
	}
	out := make([]uint64, n)
	for i := 0; i < n; i++ {
		out[i] = uint64(rawOrder[i])
	}
	return out, nil
}

// Unexported C POD struct size and alignment witnesses for ABI layout verification in tests.
func subCubicEvtCPodLayout() (sizes [2]uintptr, aligns [2]uintptr) {
	sizes = [2]uintptr{
		unsafe.Sizeof(C.SynopSubCubicConfig{}),
		unsafe.Sizeof(C.SynopSubCubicPlanResult{}),
	}
	aligns = [2]uintptr{
		unsafe.Alignof(C.SynopSubCubicConfig{}),
		unsafe.Alignof(C.SynopSubCubicPlanResult{}),
	}
	return sizes, aligns
}
