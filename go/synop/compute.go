package synop

/*
#include "synop/synop_c.h"
*/
import "C"

import (
	"fmt"
	"runtime"
)

// GgufQuantScheme identifies a GGUF weight-only block quantization layout.
type GgufQuantScheme uint32

const (
	GgufQ4_0 GgufQuantScheme = C.SYNOP_GGUF_SCHEME_Q4_0
	GgufQ8_0 GgufQuantScheme = C.SYNOP_GGUF_SCHEME_Q8_0
	GgufQ4_K GgufQuantScheme = C.SYNOP_GGUF_SCHEME_Q4_K
	GgufQ6_K GgufQuantScheme = C.SYNOP_GGUF_SCHEME_Q6_K
)

// QuantizeFp8E4M3 quantizes a 2D weight tensor [N, K] into F8E4M3FN storage plus
// per-tensor [1] or per-channel [N] F32 scales.
func QuantizeFp8E4M3(w *Tensor, perChannel bool) (wFp8 *Tensor, scale *Tensor, err error) {
	hw, err := w.handle()
	if err != nil {
		return nil, nil, err
	}
	defer runtime.KeepAlive(w)

	var rawFp8, rawScale *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_quantize_fp8_e4m3(hw, C.bool(perChannel), &rawFp8, &rawScale)
	})
	if err != nil {
		return nil, nil, err
	}
	return wrapTensor(rawFp8), wrapTensor(rawScale), nil
}

// Fp8ScaledLinear computes `y = x @ (wScale * dequant(wFp8))^T (+ bias)` using
// either FP8 E4M3FN (`isE5M2 == false`) or FP8 E5M2 (`isE5M2 == true`).
// bias is optional and may be nil.
func Fp8ScaledLinear(x, wFp8, wScale *Tensor, isE5M2 bool, bias *Tensor) (*Tensor, error) {
	hx, err := x.handle()
	if err != nil {
		return nil, err
	}
	hw, err := wFp8.handle()
	if err != nil {
		return nil, err
	}
	hs, err := wScale.handle()
	if err != nil {
		return nil, err
	}
	hb, err := optionalTensorHandle(bias)
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(x)
	defer runtime.KeepAlive(wFp8)
	defer runtime.KeepAlive(wScale)
	defer runtime.KeepAlive(bias)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_fp8_scaled_linear(hx, hw, hs, C.bool(isE5M2), hb, &rawOut)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// FusedResidualRmsNorm computes `(residual + delta, rmsnorm(residual + delta, weight, eps))`
// in a single fused decode micro-op.
func FusedResidualRmsNorm(residual, delta, weight *Tensor, eps float32) (newResidual *Tensor, normed *Tensor, err error) {
	hr, err := residual.handle()
	if err != nil {
		return nil, nil, err
	}
	hd, err := delta.handle()
	if err != nil {
		return nil, nil, err
	}
	hw, err := weight.handle()
	if err != nil {
		return nil, nil, err
	}
	defer runtime.KeepAlive(residual)
	defer runtime.KeepAlive(delta)
	defer runtime.KeepAlive(weight)

	var rawRes, rawNorm *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_fused_residual_rmsnorm(hr, hd, hw, C.float(eps), &rawRes, &rawNorm)
	})
	if err != nil {
		return nil, nil, err
	}
	return wrapTensor(rawRes), wrapTensor(rawNorm), nil
}

// FusedSiluMul computes `silu(gate) * up` in a single fused SwiGLU micro-op.
func FusedSiluMul(gate, up *Tensor) (*Tensor, error) {
	hg, err := gate.handle()
	if err != nil {
		return nil, err
	}
	hu, err := up.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(gate)
	defer runtime.KeepAlive(up)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_fused_silu_mul(hg, hu, &rawOut)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// PackGgufQ4K packs a 2D [outFeatures, inFeatures] F32 weight tensor into GGUF Q4_K U8 super-blocks.
func PackGgufQ4K(w *Tensor) (*Tensor, error) {
	hw, err := w.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(w)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_gguf_pack_q4_k(hw, &rawOut)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// PackGgufQ80 packs a 2D [outFeatures, inFeatures] F32 weight tensor into GGUF Q8_0 U8 blocks.
func PackGgufQ80(w *Tensor) (*Tensor, error) {
	hw, err := w.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(w)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_gguf_pack_q8_0(hw, &rawOut)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// GgufLinear computes a GGUF weight-only block-quantized linear projection.
// bias is optional and may be nil.
func GgufLinear(x, rawBlocks *Tensor, outFeatures, inFeatures int, scheme GgufQuantScheme, bias *Tensor) (*Tensor, error) {
	if outFeatures < 0 || inFeatures < 0 {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("gguf linear dimensions must be non-negative (got %dx%d)", outFeatures, inFeatures),
		}
	}
	hx, err := x.handle()
	if err != nil {
		return nil, err
	}
	hr, err := rawBlocks.handle()
	if err != nil {
		return nil, err
	}
	hb, err := optionalTensorHandle(bias)
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(x)
	defer runtime.KeepAlive(rawBlocks)
	defer runtime.KeepAlive(bias)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_gguf_linear(
			hx,
			hr,
			C.size_t(outFeatures),
			C.size_t(inFeatures),
			C.uint32_t(scheme),
			hb,
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// GgufDequantize dequantizes GGUF U8 wire-format blocks into a dense [outFeatures, inFeatures] F32 tensor.
func GgufDequantize(rawBlocks *Tensor, outFeatures, inFeatures int, scheme GgufQuantScheme) (*Tensor, error) {
	if outFeatures < 0 || inFeatures < 0 {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("gguf dequantize dimensions must be non-negative (got %dx%d)", outFeatures, inFeatures),
		}
	}
	hr, err := rawBlocks.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(rawBlocks)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_gguf_dequantize(
			hr,
			C.size_t(outFeatures),
			C.size_t(inFeatures),
			C.uint32_t(scheme),
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// PackGroupInt4 packs a 2D [outFeatures, inFeatures] F32 weight tensor into canonical
// N-major Group-INT4 tensors. When symmetric is true, qzeros is returned as nil.
func PackGroupInt4(w *Tensor, groupSize int, symmetric bool) (qweight, scales, qzeros *Tensor, err error) {
	if groupSize < 0 {
		return nil, nil, nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("groupSize must be non-negative, got %d", groupSize),
		}
	}
	hw, err := w.handle()
	if err != nil {
		return nil, nil, nil, err
	}
	defer runtime.KeepAlive(w)

	var rawQW, rawSc, rawQZ *C.SynopTensorHandle
	var qzSlot **C.SynopTensorHandle
	if !symmetric {
		qzSlot = &rawQZ
	}
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_group_int4_pack(
			hw,
			C.size_t(groupSize),
			C.bool(symmetric),
			&rawQW,
			&rawSc,
			qzSlot,
		)
	})
	if err != nil {
		return nil, nil, nil, err
	}
	return wrapTensor(rawQW), wrapTensor(rawSc), wrapTensor(rawQZ), nil
}

// GroupInt4Linear computes a fused Group-INT4 dequantization and linear projection.
// qzeros (for symmetric quantization) and bias are optional and may be nil.
func GroupInt4Linear(x, qweight, scales, qzeros *Tensor, groupSize int, bias *Tensor) (*Tensor, error) {
	if groupSize < 0 {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("groupSize must be non-negative, got %d", groupSize),
		}
	}
	hx, err := x.handle()
	if err != nil {
		return nil, err
	}
	hqw, err := qweight.handle()
	if err != nil {
		return nil, err
	}
	hsc, err := scales.handle()
	if err != nil {
		return nil, err
	}
	hqz, err := optionalTensorHandle(qzeros)
	if err != nil {
		return nil, err
	}
	hb, err := optionalTensorHandle(bias)
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(x)
	defer runtime.KeepAlive(qweight)
	defer runtime.KeepAlive(scales)
	defer runtime.KeepAlive(qzeros)
	defer runtime.KeepAlive(bias)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_group_int4_linear(
			hx,
			hqw,
			hsc,
			hqz,
			C.size_t(groupSize),
			hb,
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// GatedDeltaProductRecurrence executes the Householder-product Gated DeltaProduct (GDP)
// recurrence with n_h >= 1 reflections per token.
//
// Shapes:
//   - q: [B, S, H_k, D_k]
//   - k: [B, S, n_h, H_k, D_k]
//   - v: [B, S, n_h, H_v, D_v]
//   - a: [B, S, H_v]
//   - b: [B, S, n_h, H_v]
//   - aLog: [H_v]
//   - dtBias: [H_v]
//   - stateInOut: [B, H_v, D_k, D_v] (mutated in place; must not alias any input tensor)
//
// Returns the recurrence output tensor of shape [B, S, H_v, D_v].
func GatedDeltaProductRecurrence(
	q, k, v, a, b, aLog, dtBias *Tensor,
	allowNegEigval bool,
	stateInOut *Tensor,
) (*Tensor, error) {
	hq, err := q.handle()
	if err != nil {
		return nil, err
	}
	hk, err := k.handle()
	if err != nil {
		return nil, err
	}
	hv, err := v.handle()
	if err != nil {
		return nil, err
	}
	ha, err := a.handle()
	if err != nil {
		return nil, err
	}
	hb, err := b.handle()
	if err != nil {
		return nil, err
	}
	halog, err := aLog.handle()
	if err != nil {
		return nil, err
	}
	hdt, err := dtBias.handle()
	if err != nil {
		return nil, err
	}
	hstate, err := stateInOut.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(q)
	defer runtime.KeepAlive(k)
	defer runtime.KeepAlive(v)
	defer runtime.KeepAlive(a)
	defer runtime.KeepAlive(b)
	defer runtime.KeepAlive(aLog)
	defer runtime.KeepAlive(dtBias)
	defer runtime.KeepAlive(stateInOut)

	var allowNeg C.uint8_t
	if allowNegEigval {
		allowNeg = 1
	}

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_gated_deltaproduct_recurrence(
			hq,
			hk,
			hv,
			ha,
			hb,
			halog,
			hdt,
			allowNeg,
			hstate,
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// AdalnRmsnorm computes AdaLN-modulated RMSNorm:
// `y = (x * rsqrt(mean(x^2, -1) + eps) * weight) * (1.0 + scale) + shift`.
func AdalnRmsnorm(x, weight, scale, shift *Tensor, eps float32) (*Tensor, error) {
	hx, err := x.handle()
	if err != nil {
		return nil, err
	}
	hw, err := weight.handle()
	if err != nil {
		return nil, err
	}
	hscale, err := scale.handle()
	if err != nil {
		return nil, err
	}
	hshift, err := shift.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(x)
	defer runtime.KeepAlive(weight)
	defer runtime.KeepAlive(scale)
	defer runtime.KeepAlive(shift)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_adaln_rmsnorm(
			hx,
			hw,
			hscale,
			hshift,
			C.float(eps),
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// AdaptiveDeltaStateUpdate computes the adaptive-delta gated state update:
// `out = state + sigmoid(gateLogits) * softplus(baseAlphaRaw) * (proposal - state)`.
func AdaptiveDeltaStateUpdate(state, proposal, gateLogits, baseAlphaRaw *Tensor) (*Tensor, error) {
	hs, err := state.handle()
	if err != nil {
		return nil, err
	}
	hp, err := proposal.handle()
	if err != nil {
		return nil, err
	}
	hg, err := gateLogits.handle()
	if err != nil {
		return nil, err
	}
	ha, err := baseAlphaRaw.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(state)
	defer runtime.KeepAlive(proposal)
	defer runtime.KeepAlive(gateLogits)
	defer runtime.KeepAlive(baseAlphaRaw)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_compute_adaptive_delta_state_update(
			hs,
			hp,
			hg,
			ha,
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}
