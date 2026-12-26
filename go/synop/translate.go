package synop

/*
#include <stdlib.h>
#include "synop/synop_c.h"
*/
import "C"

import (
	"fmt"
	"math"
	"unsafe"
)

// WeightPlanResult holds the JSON weight remap plan and generated Python safetensors script.
type WeightPlanResult struct {
	PlanJSON     string
	PythonScript string
}

// SplitQKVResult holds separated Q, K, and V projection weight buffers.
type SplitQKVResult struct {
	Q []float32
	K []float32
	V []float32
}

// EquivalenceReport holds numerical parity diagnostics between source and target outputs.
type EquivalenceReport struct {
	Passed           bool
	NumElements      uint64
	NonFiniteCount   uint64
	MaxAbsErr        float64
	MaxRelErr        float64
	CosineSimilarity float64
}

// HubCertSummary holds the fixed-layout certification summary from CertifyModelHub.
type HubCertSummary struct {
	Certified       bool
	AllFinite       bool
	GradCheckPassed bool
	NormHasCritical bool
	DimsTestedCount uint64
	GradMaxRelErr   float64
}

// HubCertResult combines HubCertSummary with the optional full RFC 8259 JSON report.
type HubCertResult struct {
	Summary    HubCertSummary
	ReportJSON string
}

func checkedDimProduct(dims []int, ctx string) (int, error) {
	acc := 1
	for i, d := range dims {
		if d < 0 {
			return 0, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("%s: dim[%d] must be non-negative, got %d", ctx, i, d),
			}
		}
		if d == 0 {
			return 0, nil
		}
		if acc > math.MaxInt/d {
			return 0, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("%s: shape product overflows int", ctx),
			}
		}
		acc *= d
	}
	return acc, nil
}

// SupportedDialectsJSON returns a JSON array of all framework dialects supported by the Central Hub.
func SupportedDialectsJSON() (string, error) {
	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_supported_dialects_json(&raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// SupportedHFFamiliesJSON returns a JSON array of all HuggingFace architecture families supported by the Central Hub.
func SupportedHFFamiliesJSON() (string, error) {
	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_supported_hf_families_json(&raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// IngestHFConfig parses a HuggingFace config.json into canonical SynOP Model IR JSON.
// Pass an empty modelName to preserve the default architecture name from configJSON.
func IngestHFConfig(configJSON string, modelName string) (string, error) {
	cCfg := C.CString(configJSON)
	defer C.free(unsafe.Pointer(cCfg))

	var cName *C.char
	if modelName != "" {
		cName = C.CString(modelName)
		defer C.free(unsafe.Pointer(cName))
	}

	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_ingest_hf_config(cCfg, cName, &raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// PurifyAndVerify purifies in-place mutations and stateful RNG calls in canonical IR JSON
// and returns the DialectVerifier report JSON.
func PurifyAndVerify(irJSON string) (string, error) {
	cIR := C.CString(irJSON)
	defer C.free(unsafe.Pointer(cIR))

	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_purify_and_verify(cIR, &raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// TranspileIR transpiles canonical SynOP Model IR JSON to targetDialect, returning receipt JSON.
func TranspileIR(irJSON, targetDialect string) (string, error) {
	cIR := C.CString(irJSON)
	defer C.free(unsafe.Pointer(cIR))
	cTarget := C.CString(targetDialect)
	defer C.free(unsafe.Pointer(cTarget))

	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_transpile_ir(cIR, cTarget, &raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// TranspileHFConfig ingests a HuggingFace config.json and transpiles directly to targetDialect.
// Pass an empty modelName to use the default architecture name from configJSON.
func TranspileHFConfig(configJSON, targetDialect, modelName string) (string, error) {
	cCfg := C.CString(configJSON)
	defer C.free(unsafe.Pointer(cCfg))
	cTarget := C.CString(targetDialect)
	defer C.free(unsafe.Pointer(cTarget))

	var cName *C.char
	if modelName != "" {
		cName = C.CString(modelName)
		defer C.free(unsafe.Pointer(cName))
	}

	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_transpile_hf_config(cCfg, cTarget, cName, &raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// WeaveAll emits all 7 supported target dialects simultaneously from canonical SynOP Model IR JSON.
func WeaveAll(irJSON string) (string, error) {
	cIR := C.CString(irJSON)
	defer C.free(unsafe.Pointer(cIR))

	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_weave_all(cIR, &raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// BuildWeightPlan generates a weight remapping plan JSON and executable Python safetensors
// conversion script for targetDialect.
func BuildWeightPlan(irJSON, targetDialect string) (WeightPlanResult, error) {
	cIR := C.CString(irJSON)
	defer C.free(unsafe.Pointer(cIR))
	cTarget := C.CString(targetDialect)
	defer C.free(unsafe.Pointer(cTarget))

	var rawPlan, rawScript *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_build_weight_plan(cIR, cTarget, &rawPlan, &rawScript)
	})
	if err != nil {
		return WeightPlanResult{}, err
	}
	return WeightPlanResult{
		PlanJSON:     takeOwnedCString(rawPlan),
		PythonScript: takeOwnedCString(rawScript),
	}, nil
}

// Transpose2DF32 transposes a row-major [rows, cols] F32 matrix into [cols, rows].
func Transpose2DF32(src []float32, rows, cols int) ([]float32, error) {
	total, err := checkedDimProduct([]int{rows, cols}, "transpose_2d_f32")
	if err != nil {
		return nil, err
	}
	if len(src) != total {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("transpose_2d_f32 input length %d != %d", len(src), total),
		}
	}
	dst := make([]float32, total)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_translate_transpose_2d_f32(
			f32Ptr(src),
			C.size_t(rows),
			C.size_t(cols),
			f32Ptr(dst),
			C.size_t(len(dst)),
		)
	})
	if err != nil {
		return nil, err
	}
	return dst, nil
}

// TransposeOIHWToHWIOF32 converts a 4D Conv2d kernel from PyTorch [O, I, kH, kW]
// layout to JAX/Flax [kH, kW, I, O] layout.
func TransposeOIHWToHWIOF32(src []float32, o, i, kh, kw int) ([]float32, error) {
	total, err := checkedDimProduct([]int{o, i, kh, kw}, "transpose_oihw_to_hwio_f32")
	if err != nil {
		return nil, err
	}
	if len(src) != total {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("transpose_oihw_to_hwio_f32 input length %d != %d", len(src), total),
		}
	}
	dst := make([]float32, total)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_translate_transpose_oihw_to_hwio_f32(
			f32Ptr(src),
			C.size_t(o),
			C.size_t(i),
			C.size_t(kh),
			C.size_t(kw),
			f32Ptr(dst),
			C.size_t(len(dst)),
		)
	})
	if err != nil {
		return nil, err
	}
	return dst, nil
}

// TransposeHWIOToOIHWF32 converts a 4D Conv2d kernel from JAX/Flax [kH, kW, I, O]
// layout to PyTorch [O, I, kH, kW] layout.
func TransposeHWIOToOIHWF32(src []float32, kh, kw, i, o int) ([]float32, error) {
	total, err := checkedDimProduct([]int{kh, kw, i, o}, "transpose_hwio_to_oihw_f32")
	if err != nil {
		return nil, err
	}
	if len(src) != total {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("transpose_hwio_to_oihw_f32 input length %d != %d", len(src), total),
		}
	}
	dst := make([]float32, total)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_translate_transpose_hwio_to_oihw_f32(
			f32Ptr(src),
			C.size_t(kh),
			C.size_t(kw),
			C.size_t(i),
			C.size_t(o),
			f32Ptr(dst),
			C.size_t(len(dst)),
		)
	})
	if err != nil {
		return nil, err
	}
	return dst, nil
}

// SplitFusedQKVF32 splits a fused [qDim + kDim + vDim, inDim] weight matrix into separate Q, K, V slices.
func SplitFusedQKVF32(src []float32, qDim, kDim, vDim, inDim int) (SplitQKVResult, error) {
	qLen, err := checkedDimProduct([]int{qDim, inDim}, "split_fused_qkv_f32.q")
	if err != nil {
		return SplitQKVResult{}, err
	}
	kLen, err := checkedDimProduct([]int{kDim, inDim}, "split_fused_qkv_f32.k")
	if err != nil {
		return SplitQKVResult{}, err
	}
	vLen, err := checkedDimProduct([]int{vDim, inDim}, "split_fused_qkv_f32.v")
	if err != nil {
		return SplitQKVResult{}, err
	}
	if qLen > math.MaxInt-kLen || qLen+kLen > math.MaxInt-vLen {
		return SplitQKVResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "split_fused_qkv_f32 total length overflow",
		}
	}
	total := qLen + kLen + vLen
	if len(src) != total {
		return SplitQKVResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("split_fused_qkv_f32 input length %d != %d", len(src), total),
		}
	}
	res := SplitQKVResult{
		Q: make([]float32, qLen),
		K: make([]float32, kLen),
		V: make([]float32, vLen),
	}
	err = checkFFI(func() C.SynopStatus {
		return C.synop_translate_split_fused_qkv_f32(
			f32Ptr(src),
			C.size_t(qDim),
			C.size_t(kDim),
			C.size_t(vDim),
			C.size_t(inDim),
			f32Ptr(res.Q),
			f32Ptr(res.K),
			f32Ptr(res.V),
		)
	})
	if err != nil {
		return SplitQKVResult{}, err
	}
	return res, nil
}

// FuseQKVF32 concatenates separate Q, K, and V projection matrices into a fused [qDim + kDim + vDim, inDim] buffer.
func FuseQKVF32(q, k, v []float32, qDim, kDim, vDim, inDim int) ([]float32, error) {
	qLen, err := checkedDimProduct([]int{qDim, inDim}, "fuse_qkv_f32.q")
	if err != nil {
		return nil, err
	}
	kLen, err := checkedDimProduct([]int{kDim, inDim}, "fuse_qkv_f32.k")
	if err != nil {
		return nil, err
	}
	vLen, err := checkedDimProduct([]int{vDim, inDim}, "fuse_qkv_f32.v")
	if err != nil {
		return nil, err
	}
	if len(q) != qLen || len(k) != kLen || len(v) != vLen {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("fuse_qkv_f32 input length mismatch (got %d/%d/%d, want %d/%d/%d)", len(q), len(k), len(v), qLen, kLen, vLen),
		}
	}
	if qLen > math.MaxInt-kLen || qLen+kLen > math.MaxInt-vLen {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: "fuse_qkv_f32 total length overflow",
		}
	}
	dst := make([]float32, qLen+kLen+vLen)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_translate_fuse_qkv_f32(
			f32Ptr(q),
			f32Ptr(k),
			f32Ptr(v),
			C.size_t(qDim),
			C.size_t(kDim),
			C.size_t(vDim),
			C.size_t(inDim),
			f32Ptr(dst),
			C.size_t(len(dst)),
		)
	})
	if err != nil {
		return nil, err
	}
	return dst, nil
}

// RopeInterleavedToHalfF32 permutes RoPE Q/K weights from interleaved pairs to split-half layout.
func RopeInterleavedToHalfF32(src []float32, numHeads, headDim, inDim int) ([]float32, error) {
	total, err := checkedDimProduct([]int{numHeads, headDim, inDim}, "rope_interleaved_to_half_f32")
	if err != nil {
		return nil, err
	}
	if len(src) != total {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("rope_interleaved_to_half_f32 input length %d != %d", len(src), total),
		}
	}
	dst := make([]float32, total)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_translate_rope_interleaved_to_half_f32(
			f32Ptr(src),
			C.size_t(numHeads),
			C.size_t(headDim),
			C.size_t(inDim),
			f32Ptr(dst),
			C.size_t(len(dst)),
		)
	})
	if err != nil {
		return nil, err
	}
	return dst, nil
}

// RopeHalfToInterleavedF32 permutes RoPE Q/K weights from split-half layout to interleaved pairs.
func RopeHalfToInterleavedF32(src []float32, numHeads, headDim, inDim int) ([]float32, error) {
	total, err := checkedDimProduct([]int{numHeads, headDim, inDim}, "rope_half_to_interleaved_f32")
	if err != nil {
		return nil, err
	}
	if len(src) != total {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("rope_half_to_interleaved_f32 input length %d != %d", len(src), total),
		}
	}
	dst := make([]float32, total)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_translate_rope_half_to_interleaved_f32(
			f32Ptr(src),
			C.size_t(numHeads),
			C.size_t(headDim),
			C.size_t(inDim),
			f32Ptr(dst),
			C.size_t(len(dst)),
		)
	})
	if err != nil {
		return nil, err
	}
	return dst, nil
}

// VerifyEquivalenceF32 verifies numerical equivalence between sourceOut and targetOut
// using elementwise tolerances (rtol, atol) and cosine similarity.
func VerifyEquivalenceF32(sourceOut, targetOut []float32, rtol, atol float64) (EquivalenceReport, error) {
	if len(sourceOut) != len(targetOut) {
		return EquivalenceReport{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("verify_equivalence_f32 length mismatch (%d != %d)", len(sourceOut), len(targetOut)),
		}
	}
	var raw C.SynopEquivalenceReport
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_verify_equivalence_f32(
			f32Ptr(sourceOut),
			f32Ptr(targetOut),
			C.size_t(len(sourceOut)),
			C.double(rtol),
			C.double(atol),
			&raw,
		)
	})
	if err != nil {
		return EquivalenceReport{}, err
	}
	return EquivalenceReport{
		Passed:           raw.passed != 0,
		NumElements:      uint64(raw.num_elements),
		NonFiniteCount:   uint64(raw.non_finite_count),
		MaxAbsErr:        float64(raw.max_abs_err),
		MaxRelErr:        float64(raw.max_rel_err),
		CosineSimilarity: float64(raw.cosine_similarity),
	}, nil
}

// CertifyModelHub runs live forward finiteness, NormChecker, and GradientChecker
// certification across batchDims for a canonical SynOP Model IR JSON.
func CertifyModelHub(irJSON string, batchDims []int, seed uint64, includeJSON bool) (HubCertResult, error) {
	cIR := C.CString(irJSON)
	defer C.free(unsafe.Pointer(cIR))

	cDims, err := intsToSizeT(batchDims, "batchDims")
	if err != nil {
		return HubCertResult{}, err
	}

	var rawSummary C.SynopHubCertSummary
	var rawJSON *C.char
	var jsonSlot **C.char
	if includeJSON {
		jsonSlot = &rawJSON
	}

	err = checkFFI(func() C.SynopStatus {
		return C.synop_translate_certify_model_hub(
			cIR,
			sizeTPtr(cDims),
			C.size_t(len(cDims)),
			C.uint64_t(seed),
			&rawSummary,
			jsonSlot,
		)
	})
	if err != nil {
		return HubCertResult{}, err
	}
	res := HubCertResult{
		Summary: HubCertSummary{
			Certified:       rawSummary.certified != 0,
			AllFinite:       rawSummary.all_finite != 0,
			GradCheckPassed: rawSummary.grad_check_passed != 0,
			NormHasCritical: rawSummary.norm_has_critical != 0,
			DimsTestedCount: uint64(rawSummary.dims_tested_count),
			GradMaxRelErr:   float64(rawSummary.grad_max_rel_err),
		},
	}
	if includeJSON {
		res.ReportJSON = takeOwnedCString(rawJSON)
	}
	return res, nil
}

// ListRewriteOpsJSON returns a JSON array of all canonical rewrite op keys in RewriteRegistry.
func ListRewriteOpsJSON() (string, error) {
	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_list_rewrite_ops_json(&raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// SymbolThroughHubJSON translates a source framework symbol through the SynOP Hub
// to a target dialect rewrite rule JSON.
func SymbolThroughHubJSON(sourceDialect, symbol, targetDialect string) (string, error) {
	cSrc := C.CString(sourceDialect)
	defer C.free(unsafe.Pointer(cSrc))
	cSym := C.CString(symbol)
	defer C.free(unsafe.Pointer(cSym))
	cTgt := C.CString(targetDialect)
	defer C.free(unsafe.Pointer(cTgt))

	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_symbol_through_hub_json(cSrc, cSym, cTgt, &raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}

// KwargThroughHubJSON projects a keyword argument through the SynOP Hub
// (`sourceDialect kwarg -> canonical -> targetDialect`) as JSON.
func KwargThroughHubJSON(sourceDialect, canonicalOp, kwarg, targetDialect string) (string, error) {
	cSrc := C.CString(sourceDialect)
	defer C.free(unsafe.Pointer(cSrc))
	cOp := C.CString(canonicalOp)
	defer C.free(unsafe.Pointer(cOp))
	cKw := C.CString(kwarg)
	defer C.free(unsafe.Pointer(cKw))
	cTgt := C.CString(targetDialect)
	defer C.free(unsafe.Pointer(cTgt))

	var raw *C.char
	err := checkFFI(func() C.SynopStatus {
		return C.synop_translate_kwarg_through_hub_json(cSrc, cOp, cKw, cTgt, &raw)
	})
	if err != nil {
		return "", err
	}
	return takeOwnedCString(raw), nil
}
