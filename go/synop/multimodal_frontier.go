package synop

/*
#include <stdlib.h>
#include "synop/synop_c.h"

static SynopStatus synop_go_negative_wer_reward(
    char** ref_words,
    size_t ref_count,
    char** hyp_words,
    size_t hyp_count,
    double* out_reward
) {
    return synop_negative_wer_reward(
        (const char* const*)ref_words,
        ref_count,
        (const char* const*)hyp_words,
        hyp_count,
        out_reward
    );
}
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

func boolToU8(b bool) C.uint8_t {
	if b {
		return 1
	}
	return 0
}

// allocCStringArray copies a Go string slice into a C-heap array of C strings so
// zero Go pointers cross the cgo boundary. The caller must invoke cleanup() via defer.
func allocCStringArray(words []string) (**C.char, func()) {
	n := len(words)
	if n == 0 {
		return nil, func() {}
	}
	ptrSize := unsafe.Sizeof((*C.char)(nil))
	raw := C.malloc(C.size_t(n) * C.size_t(ptrSize))
	if raw == nil {
		panic("synop: C.malloc failed for C string pointer array")
	}
	arr := (**C.char)(raw)
	view := unsafe.Slice(arr, n)
	for i, w := range words {
		view[i] = C.CString(w)
	}
	cleanup := func() {
		for i := 0; i < n; i++ {
			if view[i] != nil {
				C.free(unsafe.Pointer(view[i]))
				view[i] = nil
			}
		}
		C.free(raw)
	}
	return arr, cleanup
}

// ============================================================================
// Layer 1 Compute Multimodal Frontier Ops (7 C99 symbols)
// ============================================================================

// RadialSpatiotemporalAttn computes hierarchical O(N log N) radial spatiotemporal
// sparse attention over [B, H, N, D] F32 queries and [B, H_kv, N, D] F32 keys/values
// (N == frames * spatialTokens, H % H_kv == 0).
// Returns the output tensor [B, H, N, D] and active attention density in (0, 1].
func RadialSpatiotemporalAttn(
	q, k, v *Tensor,
	frames, spatialTokens, baseBandWidth int,
	causalTemporal bool,
) (*Tensor, float32, error) {
	if frames < 0 || spatialTokens < 0 || baseBandWidth < 0 {
		return nil, 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("radial_spatiotemporal_attn dimensions must be non-negative (got frames=%d, spatialTokens=%d, baseBandWidth=%d)", frames, spatialTokens, baseBandWidth),
		}
	}
	hq, err := q.handle()
	if err != nil {
		return nil, 0, err
	}
	hk, err := k.handle()
	if err != nil {
		return nil, 0, err
	}
	hv, err := v.handle()
	if err != nil {
		return nil, 0, err
	}
	defer runtime.KeepAlive(q)
	defer runtime.KeepAlive(k)
	defer runtime.KeepAlive(v)

	var rawOut *C.SynopTensorHandle
	var density C.float
	err = checkFFI(func() C.SynopStatus {
		return C.synop_radial_spatiotemporal_attn(
			hq,
			hk,
			hv,
			C.size_t(frames),
			C.size_t(spatialTokens),
			C.size_t(baseBandWidth),
			boolToU8(causalTemporal),
			&rawOut,
			&density,
		)
	})
	if err != nil {
		return nil, 0, err
	}
	return wrapTensor(rawOut), float32(density), nil
}

// Svg2SemanticBlockSparseAttn computes deterministic semantic k-means permutation
// and centroid-routed block-sparse attention (SVG2) over [B, H, N, D] F32 queries
// and [B, H_kv, N, D] F32 keys/values.
// Returns the output tensor [B, H, N, D] and active attention density in (0, 1].
func Svg2SemanticBlockSparseAttn(
	q, k, v *Tensor,
	numClusters, topKClusters, kmeansIters int,
	causal bool,
) (*Tensor, float32, error) {
	if numClusters < 0 || topKClusters < 0 || kmeansIters < 0 {
		return nil, 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("svg2_semantic_block_sparse_attn parameters must be non-negative (got numClusters=%d, topKClusters=%d, kmeansIters=%d)", numClusters, topKClusters, kmeansIters),
		}
	}
	hq, err := q.handle()
	if err != nil {
		return nil, 0, err
	}
	hk, err := k.handle()
	if err != nil {
		return nil, 0, err
	}
	hv, err := v.handle()
	if err != nil {
		return nil, 0, err
	}
	defer runtime.KeepAlive(q)
	defer runtime.KeepAlive(k)
	defer runtime.KeepAlive(v)

	var rawOut *C.SynopTensorHandle
	var density C.float
	err = checkFFI(func() C.SynopStatus {
		return C.synop_svg2_semantic_block_sparse_attn(
			hq,
			hk,
			hv,
			C.size_t(numClusters),
			C.size_t(topKClusters),
			C.size_t(kmeansIters),
			boolToU8(causal),
			&rawOut,
			&density,
		)
	})
	if err != nil {
		return nil, 0, err
	}
	return wrapTensor(rawOut), float32(density), nil
}

// SageSmoothQuantAttn computes outlier-smoothed per-block symmetric INT8 quantized
// attention (SageAttention) over [B, H, N, D] F32 queries and [B, H_kv, N, D] keys/values.
func SageSmoothQuantAttn(
	q, k, v *Tensor,
	blockSize int,
	causal bool,
) (*Tensor, error) {
	if blockSize < 0 {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("sage_smooth_quant_attn blockSize must be non-negative, got %d", blockSize),
		}
	}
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
	defer runtime.KeepAlive(q)
	defer runtime.KeepAlive(k)
	defer runtime.KeepAlive(v)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_sage_smooth_quant_attn(
			hq,
			hk,
			hv,
			C.size_t(blockSize),
			boolToU8(causal),
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// TdtTransducerForwardLoss computes the exact log-space Token-and-Duration Transducer
// (TDT) forward negative log-likelihood loss over [B, T, U+1, V] tokenLogits and
// [B, T, U+1, D_dur] durationLogits with ragged per-utterance targets.
func TdtTransducerForwardLoss(
	tokenLogits, durationLogits *Tensor,
	targets [][]uint32,
	inputLengths []int,
	durations []int,
	blankID uint32,
) (float32, error) {
	htok, err := tokenLogits.handle()
	if err != nil {
		return 0, err
	}
	hdur, err := durationLogits.handle()
	if err != nil {
		return 0, err
	}
	defer runtime.KeepAlive(tokenLogits)
	defer runtime.KeepAlive(durationLogits)

	batchSize := len(targets)
	if batchSize == 0 {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: "tdt_transducer_forward_loss requires non-empty targets",
		}
	}
	if len(inputLengths) != batchSize {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("tdt_transducer_forward_loss inputLengths length %d != batchSize %d", len(inputLengths), batchSize),
		}
	}
	if len(durations) == 0 {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: "tdt_transducer_forward_loss requires non-empty durations",
		}
	}

	cInputLens, err := intsToSizeT(inputLengths, "inputLengths")
	if err != nil {
		return 0, err
	}
	cDurations, err := intsToSizeT(durations, "durations")
	if err != nil {
		return 0, err
	}

	totalTargets := 0
	for _, seq := range targets {
		totalTargets += len(seq)
	}
	targetsFlat := make([]uint32, 0, totalTargets)
	cTargetLens := make([]C.size_t, batchSize)
	for i, seq := range targets {
		cTargetLens[i] = C.size_t(len(seq))
		targetsFlat = append(targetsFlat, seq...)
	}

	var loss C.float
	err = checkFFI(func() C.SynopStatus {
		return C.synop_tdt_transducer_forward_loss(
			htok,
			hdur,
			u32Ptr(targetsFlat),
			C.size_t(len(targetsFlat)),
			sizeTPtr(cTargetLens),
			sizeTPtr(cInputLens),
			C.size_t(batchSize),
			sizeTPtr(cDurations),
			C.size_t(len(cDurations)),
			C.uint32_t(blankID),
			&loss,
		)
	})
	if err != nil {
		return 0, err
	}
	return float32(loss), nil
}

// TdtGreedyDecodeResult holds emitted token IDs, frame timestamps, and skipped frame count
// returned by TdtGreedyDecode.
type TdtGreedyDecodeResult struct {
	Tokens        []uint32
	Timestamps    []int
	FramesSkipped int
}

// TdtGreedyDecode performs single-utterance Token-and-Duration Transducer (TDT)
// greedy decoding with multi-frame skipping over 2D [T, V] tokenLogits and
// [T, D_dur] durationLogits.
func TdtGreedyDecode(
	tokenLogits, durationLogits *Tensor,
	durations []int,
	blankID uint32,
	maxSymbolsPerStep int,
) (TdtGreedyDecodeResult, error) {
	htok, err := tokenLogits.handle()
	if err != nil {
		return TdtGreedyDecodeResult{}, err
	}
	hdur, err := durationLogits.handle()
	if err != nil {
		return TdtGreedyDecodeResult{}, err
	}
	defer runtime.KeepAlive(tokenLogits)
	defer runtime.KeepAlive(durationLogits)

	if len(durations) == 0 {
		return TdtGreedyDecodeResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "tdt_greedy_decode requires non-empty durations",
		}
	}
	if maxSymbolsPerStep < 0 {
		return TdtGreedyDecodeResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("tdt_greedy_decode maxSymbolsPerStep must be non-negative, got %d", maxSymbolsPerStep),
		}
	}
	cDurations, err := intsToSizeT(durations, "durations")
	if err != nil {
		return TdtGreedyDecodeResult{}, err
	}

	const initialCap = 64
	tokBuf := make([]uint32, initialCap)
	tsBuf := make([]C.size_t, initialCap)
	var outLen C.size_t
	var framesSkipped C.size_t

	callDecode := func() error {
		return checkFFI(func() C.SynopStatus {
			return C.synop_tdt_greedy_decode(
				htok,
				hdur,
				sizeTPtr(cDurations),
				C.size_t(len(cDurations)),
				C.uint32_t(blankID),
				C.size_t(maxSymbolsPerStep),
				u32Ptr(tokBuf),
				sizeTPtr(tsBuf),
				C.size_t(len(tokBuf)),
				&outLen,
				&framesSkipped,
			)
		})
	}

	err = callDecode()
	if err != nil && int(outLen) > len(tokBuf) {
		tokBuf = make([]uint32, int(outLen))
		tsBuf = make([]C.size_t, int(outLen))
		err = callDecode()
	}
	if err != nil {
		return TdtGreedyDecodeResult{}, err
	}

	n := int(outLen)
	tokens := make([]uint32, n)
	copy(tokens, tokBuf[:n])
	timestamps := make([]int, n)
	for i := 0; i < n; i++ {
		timestamps[i] = int(tsBuf[i])
	}
	return TdtGreedyDecodeResult{
		Tokens:        tokens,
		Timestamps:    timestamps,
		FramesSkipped: int(framesSkipped),
	}, nil
}

// FastDctActionEncode encodes 3D [B, H, A] F32 continuous action chunks using an
// orthonormal Type-II DCT along horizon axis H and uniform scalar quantization with scale > 0.
// Returns quantized I32 tokens [B, H, A] and, when includeCoeffs is true, exact F32 DCT-II
// coefficients [B, H, A] (otherwise coeffsF32 is nil).
func FastDctActionEncode(actions *Tensor, scale float32, includeCoeffs bool) (tokensI32 *Tensor, coeffsF32 *Tensor, err error) {
	ha, err := actions.handle()
	if err != nil {
		return nil, nil, err
	}
	defer runtime.KeepAlive(actions)

	var rawTokens, rawCoeffs *C.SynopTensorHandle
	var coeffSlot **C.SynopTensorHandle
	if includeCoeffs {
		coeffSlot = &rawCoeffs
	}
	err = checkFFI(func() C.SynopStatus {
		return C.synop_fast_dct_action_encode(ha, C.float(scale), &rawTokens, coeffSlot)
	})
	if err != nil {
		return nil, nil, err
	}
	return wrapTensor(rawTokens), wrapTensor(rawCoeffs), nil
}

// FastDctActionDecode dequantizes and applies an orthonormal Type-III IDCT along
// horizon axis H of [B, H, A] I32 or F32 tokens, reconstructing [B, H, A] F32 actions.
func FastDctActionDecode(tokens *Tensor, scale float32) (*Tensor, error) {
	ht, err := tokens.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(tokens)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_fast_dct_action_decode(ht, C.float(scale), &rawOut)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// ============================================================================
// Layer 3 NN Looped Diffusion & Real-Time Chunking (2 C99 symbols)
// ============================================================================

// RtcBlendPrefixInpaint stitches proposedChunk onto prevChunk (both flattened [horizon, actionDim])
// for Real-Time Chunking (RTC):
//   - steps [0, committedPrefixLen) are preserved bit-identically from prevChunk,
//   - steps [committedPrefixLen, min(committedPrefixLen+delaySteps, horizon)) apply
//     exponential soft-mask blending with decay softMaskDecay > 0,
//   - remaining suffix steps are copied bit-identically from proposedChunk.
func RtcBlendPrefixInpaint(
	prevChunk, proposedChunk []float32,
	horizon, actionDim, committedPrefixLen, delaySteps int,
	softMaskDecay float32,
) ([]float32, error) {
	if horizon <= 0 || actionDim <= 0 || committedPrefixLen < 0 || delaySteps < 0 {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("rtc_blend_prefix_inpaint invalid dimensions (horizon=%d, actionDim=%d, committedPrefixLen=%d, delaySteps=%d)", horizon, actionDim, committedPrefixLen, delaySteps),
		}
	}
	total, err := checkedDimProduct([]int{horizon, actionDim}, "rtc_blend_prefix_inpaint")
	if err != nil {
		return nil, err
	}
	if len(prevChunk) != total || len(proposedChunk) != total {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("rtc_blend_prefix_inpaint chunk length mismatch (got prev=%d, proposed=%d, want %d)", len(prevChunk), len(proposedChunk), total),
		}
	}

	out := make([]float32, total)
	err = checkFFI(func() C.SynopStatus {
		return C.synop_rtc_blend_prefix_inpaint(
			f32Ptr(prevChunk),
			f32Ptr(proposedChunk),
			C.size_t(horizon),
			C.size_t(actionDim),
			C.size_t(committedPrefixLen),
			C.size_t(delaySteps),
			C.float(softMaskDecay),
			f32Ptr(out),
			C.size_t(len(out)),
		)
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// LatentCycleShiftFrames applies circular frame-axis shift (inverse == false) or
// bit-identical inverse unshift (inverse == true) along axis 1 of a 4D [B, F, S, D]
// video latent tensor.
func LatentCycleShiftFrames(videoLatent *Tensor, shiftOffset int, inverse bool) (*Tensor, error) {
	if shiftOffset < 0 {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("latent_cycle_shift_frames shiftOffset must be non-negative, got %d", shiftOffset),
		}
	}
	hv, err := videoLatent.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(videoLatent)

	var rawOut *C.SynopTensorHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_latent_cycle_shift_frames(
			hv,
			C.size_t(shiftOffset),
			boolToU8(inverse),
			&rawOut,
		)
	})
	if err != nil {
		return nil, err
	}
	return wrapTensor(rawOut), nil
}

// ============================================================================
// Layer 6 Multimodal & Physical AI Distillation / RL Primitives (6 C99 symbols)
// ============================================================================

// KLKind selects the KL divergence estimator used by ReinFlow and RL policy losses.
type KLKind uint32

const (
	KLK1 KLKind = C.SYNOP_RL_KL_K1
	KLK2 KLKind = C.SYNOP_RL_KL_K2
	KLK3 KLKind = C.SYNOP_RL_KL_K3
)

// MeanFlowResult holds scalar diagnostics, target average velocity, and exact
// analytical gradient d(EffectivePotentialLoss)/d(uPred) from MeanFlowStep.
type MeanFlowResult struct {
	R                      float64
	T                      float64
	IntervalSpan           float64
	AdaptiveWeight         float64
	MSELoss                float64
	Loss                   float64
	EffectivePotentialLoss float64
	OneStepNFEResidual     float64
	UTarget                []float64
	DUPred                 []float64
}

// MeanFlowStep evaluates one MeanFlow average-velocity distillation step over
// interval [r, t] (0 <= r <= t <= 1) with adaptive p-norm weighting and optional
// JVP norm clipping. Pass jvpClipNorm == nil to disable JVP norm clipping.
func MeanFlowStep(
	uPred, vT, jvpDuDt []float64,
	r, t, adaptiveP, adaptiveC float64,
	jvpClipNorm *float64,
) (MeanFlowResult, error) {
	dim := len(uPred)
	if dim == 0 {
		return MeanFlowResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "mean_flow_step requires non-empty input slices",
		}
	}
	if len(vT) != dim || len(jvpDuDt) != dim {
		return MeanFlowResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("mean_flow_step input lengths must match (got uPred=%d, vT=%d, jvpDuDt=%d)", len(uPred), len(vT), len(jvpDuDt)),
		}
	}

	var hasClip C.uint8_t
	var clipVal C.double
	if jvpClipNorm != nil {
		hasClip = 1
		clipVal = C.double(*jvpClipNorm)
	}

	uTarget := make([]float64, dim)
	dUPred := make([]float64, dim)
	var raw C.SynopMeanFlowResult
	err := checkFFI(func() C.SynopStatus {
		return C.synop_mean_flow_step(
			f64Ptr(uPred),
			f64Ptr(vT),
			f64Ptr(jvpDuDt),
			C.size_t(dim),
			C.double(r),
			C.double(t),
			C.double(adaptiveP),
			C.double(adaptiveC),
			hasClip,
			clipVal,
			f64Ptr(uTarget),
			f64Ptr(dUPred),
			&raw,
		)
	})
	if err != nil {
		return MeanFlowResult{}, err
	}
	return MeanFlowResult{
		R:                      float64(raw.r),
		T:                      float64(raw.t),
		IntervalSpan:           float64(raw.interval_span),
		AdaptiveWeight:         float64(raw.adaptive_weight),
		MSELoss:                float64(raw.mse_loss),
		Loss:                   float64(raw.loss),
		EffectivePotentialLoss: float64(raw.effective_potential_loss),
		OneStepNFEResidual:     float64(raw.one_step_nfe_residual),
		UTarget:                uTarget,
		DUPred:                 dUPred,
	}, nil
}

// ShortcutScfmResult holds losses, shortcut target velocity, and analytical
// gradients returned by ShortcutScfmStep. DSBase is nil when no Flow-Matching
// anchor (fmSBase, fmVTrue) is supplied.
type ShortcutScfmResult struct {
	T              float64
	StepSizeD      float64
	SCLoss         float64
	FMLoss         float64
	CumulativeLoss float64
	TotalLoss      float64
	STarget        []float64
	DS2D           []float64
	DSBase         []float64
}

// ShortcutScfmStep evaluates one Shortcut Models / SCFM velocity distillation step
// with optional Flow-Matching anchor (fmSBase, fmVTrue — either both empty/nil or
// both matching len(s2d)) and optional cumulative consistency target (cumulativeTarget —
// empty/nil or matching len(s2d)).
func ShortcutScfmStep(
	s2d, s1, s2 []float64,
	t, stepSizeD float64,
	fmSBase, fmVTrue, cumulativeTarget []float64,
	scWeight, fmWeight, cumulativeWeight float64,
) (ShortcutScfmResult, error) {
	dim := len(s2d)
	if dim == 0 {
		return ShortcutScfmResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "shortcut_scfm_step requires non-empty input slices",
		}
	}
	if len(s1) != dim || len(s2) != dim {
		return ShortcutScfmResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("shortcut_scfm_step input lengths must match (got s2d=%d, s1=%d, s2=%d)", len(s2d), len(s1), len(s2)),
		}
	}

	hasFmBase := len(fmSBase) > 0
	hasFmTrue := len(fmVTrue) > 0
	if hasFmBase != hasFmTrue {
		return ShortcutScfmResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "shortcut_scfm_step: fmSBase and fmVTrue must either both be empty/nil or both be non-empty",
		}
	}
	var fmBasePtr, fmTruePtr, dSBasePtr *C.double
	var dSBase []float64
	if hasFmBase {
		if len(fmSBase) != dim || len(fmVTrue) != dim {
			return ShortcutScfmResult{}, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("shortcut_scfm_step FM anchor lengths must equal %d (got fmSBase=%d, fmVTrue=%d)", dim, len(fmSBase), len(fmVTrue)),
			}
		}
		fmBasePtr = f64Ptr(fmSBase)
		fmTruePtr = f64Ptr(fmVTrue)
		dSBase = make([]float64, dim)
		dSBasePtr = f64Ptr(dSBase)
	}

	var cumPtr *C.double
	if len(cumulativeTarget) > 0 {
		if len(cumulativeTarget) != dim {
			return ShortcutScfmResult{}, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("shortcut_scfm_step cumulativeTarget length %d != %d", len(cumulativeTarget), dim),
			}
		}
		cumPtr = f64Ptr(cumulativeTarget)
	}

	sTarget := make([]float64, dim)
	dS2D := make([]float64, dim)
	var raw C.SynopShortcutScfmResult
	err := checkFFI(func() C.SynopStatus {
		return C.synop_shortcut_scfm_step(
			f64Ptr(s2d),
			f64Ptr(s1),
			f64Ptr(s2),
			C.size_t(dim),
			C.double(t),
			C.double(stepSizeD),
			fmBasePtr,
			fmTruePtr,
			cumPtr,
			C.double(scWeight),
			C.double(fmWeight),
			C.double(cumulativeWeight),
			f64Ptr(sTarget),
			f64Ptr(dS2D),
			dSBasePtr,
			&raw,
		)
	})
	if err != nil {
		return ShortcutScfmResult{}, err
	}
	return ShortcutScfmResult{
		T:              float64(raw.t),
		StepSizeD:      float64(raw.step_size_d),
		SCLoss:         float64(raw.sc_loss),
		FMLoss:         float64(raw.fm_loss),
		CumulativeLoss: float64(raw.cumulative_loss),
		TotalLoss:      float64(raw.total_loss),
		STarget:        sTarget,
		DS2D:           dS2D,
		DSBase:         dSBase,
	}, nil
}

// GrpoGuardConfig configures cross-group log-ratio variance normalization and
// regulated asymmetric clipping [1 - EpsLow, 1 + EpsHigh] for GRPO-Guard.
type GrpoGuardConfig struct {
	TargetStd       float64
	VarianceEps     float64
	EpsLow          float64
	EpsHigh         float64
	CenterLogRatios bool
	AlwaysNormalize bool
}

// DefaultGrpoGuardConfig returns the default GRPO-Guard configuration matching
// Rust GrpoGuardConfig::default().
func DefaultGrpoGuardConfig() GrpoGuardConfig {
	return GrpoGuardConfig{
		TargetStd:       0.2,
		VarianceEps:     1e-8,
		EpsLow:          0.2,
		EpsHigh:         0.28,
		CenterLogRatios: false,
		AlwaysNormalize: false,
	}
}

// GrpoGuardResult holds normalized log-ratios, unclipped/regulated importance
// ratios, and group dispersion statistics returned by GrpoGuardRegulatedRatio.
type GrpoGuardResult struct {
	RawMean             float64
	RawStd              float64
	NormalizationScale  float64
	ClipFraction        float64
	NormalizedLogRatios []float64
	UnclippedRatios     []float64
	RegulatedRatios     []float64
}

// GrpoGuardRegulatedRatio normalizes per-timestep cross-group log-ratio variance
// and applies regulated asymmetric clipping [1 - EpsLow, 1 + EpsHigh].
// Pass cfg == nil to use Rust's default GrpoGuardConfig.
func GrpoGuardRegulatedRatio(groupLogRatios []float64, cfg *GrpoGuardConfig) (GrpoGuardResult, error) {
	n := len(groupLogRatios)
	if n == 0 {
		return GrpoGuardResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "grpo_guard_regulated_ratio requires non-empty groupLogRatios",
		}
	}

	var cCfg C.SynopGrpoGuardConfig
	var cfgPtr *C.SynopGrpoGuardConfig
	if cfg != nil {
		cCfg = C.SynopGrpoGuardConfig{
			target_std:        C.double(cfg.TargetStd),
			variance_eps:      C.double(cfg.VarianceEps),
			eps_low:           C.double(cfg.EpsLow),
			eps_high:          C.double(cfg.EpsHigh),
			center_log_ratios: boolToU8(cfg.CenterLogRatios),
			always_normalize:  boolToU8(cfg.AlwaysNormalize),
		}
		cfgPtr = &cCfg
	}

	normLR := make([]float64, n)
	unclipped := make([]float64, n)
	regulated := make([]float64, n)
	var raw C.SynopGrpoGuardResult
	err := checkFFI(func() C.SynopStatus {
		return C.synop_grpo_guard_regulated_ratio(
			f64Ptr(groupLogRatios),
			C.size_t(n),
			cfgPtr,
			f64Ptr(normLR),
			f64Ptr(unclipped),
			f64Ptr(regulated),
			&raw,
		)
	})
	if err != nil {
		return GrpoGuardResult{}, err
	}
	return GrpoGuardResult{
		RawMean:             float64(raw.raw_mean),
		RawStd:              float64(raw.raw_std),
		NormalizationScale:  float64(raw.normalization_scale),
		ClipFraction:        float64(raw.clip_fraction),
		NormalizedLogRatios: normLR,
		UnclippedRatios:     unclipped,
		RegulatedRatios:     regulated,
	}, nil
}

// NegativeWerReward computes the exact Levenshtein word edit distance reward
// (-WER <= 0.0) between referenceWords and hypothesisWords. Empty slices are allowed.
func NegativeWerReward(referenceWords, hypothesisWords []string) (float64, error) {
	refArr, freeRef := allocCStringArray(referenceWords)
	defer freeRef()
	hypArr, freeHyp := allocCStringArray(hypothesisWords)
	defer freeHyp()

	var outReward C.double
	err := checkFFI(func() C.SynopStatus {
		return C.synop_go_negative_wer_reward(
			refArr,
			C.size_t(len(referenceWords)),
			hypArr,
			C.size_t(len(hypothesisWords)),
			&outReward,
		)
	})
	if err != nil {
		return 0, err
	}
	return float64(outReward), nil
}

// ReinFlowConfig configures the ReinFlow SDE trajectory PPO/GRPO objective.
type ReinFlowConfig struct {
	ClipLow     float64
	ClipHigh    float64
	EntropyCoef float64
	KLBeta      float64
	MinLogSigma float64
	MaxLogSigma float64
	KLKind      KLKind
	UseDrGRPO   bool
}

// DefaultReinFlowConfig returns the default ReinFlow configuration matching
// Rust ReinFlowConfig::default().
func DefaultReinFlowConfig() ReinFlowConfig {
	return ReinFlowConfig{
		ClipLow:     0.2,
		ClipHigh:    0.2,
		EntropyCoef: 0.01,
		KLBeta:      0.02,
		MinLogSigma: -10.0,
		MaxLogSigma: 2.0,
		KLKind:      KLK3,
		UseDrGRPO:   false,
	}
}

// ReinFlowResult holds trajectory log-probabilities, surrogate loss components,
// and exact analytical gradients d(TotalLoss)/d(muFlat) and d(TotalLoss)/d(logSigmaFlat).
type ReinFlowResult struct {
	TotalLogProb    float64
	ImportanceRatio float64
	PolicyLoss      float64
	Entropy         float64
	KLLoss          float64
	ApproxKL        float64
	TotalLoss       float64
	Clipped         bool
	PerStepLogProbs []float64
	DMuFlat         []float64
	DLogSigmaFlat   []float64
}

// ReinFlowStepLoss evaluates the ReinFlow PPO/GRPO clipped SDE trajectory surrogate
// objective over row-major flattened [numSteps, actionDim] arrays.
// Pass refLogProb == nil to omit reference KL anchoring; pass cfg == nil to use
// Rust's default ReinFlowConfig.
func ReinFlowStepLoss(
	muFlat, logSigmaFlat, nextActionsFlat []float64,
	numSteps, actionDim int,
	oldLogProb, advantage float64,
	refLogProb *float64,
	cfg *ReinFlowConfig,
) (ReinFlowResult, error) {
	if numSteps <= 0 || actionDim <= 0 {
		return ReinFlowResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("reinflow_step_loss requires numSteps > 0 and actionDim > 0 (got %dx%d)", numSteps, actionDim),
		}
	}
	total, err := checkedDimProduct([]int{numSteps, actionDim}, "reinflow_step_loss")
	if err != nil {
		return ReinFlowResult{}, err
	}
	if len(muFlat) != total || len(logSigmaFlat) != total || len(nextActionsFlat) != total {
		return ReinFlowResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("reinflow_step_loss input lengths must equal %d (got mu=%d, logSigma=%d, nextActions=%d)", total, len(muFlat), len(logSigmaFlat), len(nextActionsFlat)),
		}
	}

	var hasRef C.uint8_t
	var refVal C.double
	if refLogProb != nil {
		hasRef = 1
		refVal = C.double(*refLogProb)
	}

	var cCfg C.SynopReinFlowConfig
	var cfgPtr *C.SynopReinFlowConfig
	if cfg != nil {
		cCfg = C.SynopReinFlowConfig{
			clip_low:      C.double(cfg.ClipLow),
			clip_high:     C.double(cfg.ClipHigh),
			entropy_coef:  C.double(cfg.EntropyCoef),
			kl_beta:       C.double(cfg.KLBeta),
			min_log_sigma: C.double(cfg.MinLogSigma),
			max_log_sigma: C.double(cfg.MaxLogSigma),
			kl_kind:       C.uint32_t(cfg.KLKind),
			use_dr_grpo:   boolToU8(cfg.UseDrGRPO),
		}
		cfgPtr = &cCfg
	}

	perStepLP := make([]float64, numSteps)
	dMu := make([]float64, total)
	dLogSigma := make([]float64, total)
	var raw C.SynopReinFlowResult
	err = checkFFI(func() C.SynopStatus {
		return C.synop_reinflow_step_loss(
			f64Ptr(muFlat),
			f64Ptr(logSigmaFlat),
			f64Ptr(nextActionsFlat),
			C.size_t(numSteps),
			C.size_t(actionDim),
			C.double(oldLogProb),
			C.double(advantage),
			hasRef,
			refVal,
			cfgPtr,
			f64Ptr(perStepLP),
			f64Ptr(dMu),
			f64Ptr(dLogSigma),
			&raw,
		)
	})
	if err != nil {
		return ReinFlowResult{}, err
	}
	return ReinFlowResult{
		TotalLogProb:    float64(raw.total_log_prob),
		ImportanceRatio: float64(raw.importance_ratio),
		PolicyLoss:      float64(raw.policy_loss),
		Entropy:         float64(raw.entropy),
		KLLoss:          float64(raw.kl_loss),
		ApproxKL:        float64(raw.approx_kl),
		TotalLoss:       float64(raw.total_loss),
		Clipped:         raw.clipped != 0,
		PerStepLogProbs: perStepLP,
		DMuFlat:         dMu,
		DLogSigmaFlat:   dLogSigma,
	}, nil
}

// FqlConfig configures the 3-term Flow Q-Learning (FQL) objective.
type FqlConfig struct {
	Gamma        float64
	AlphaDistill float64
	BCWeight     float64
	CriticWeight float64
	ActorWeight  float64
}

// DefaultFqlConfig returns the default Flow Q-Learning configuration matching
// Rust FlowQlearningConfig::default().
func DefaultFqlConfig() FqlConfig {
	return FqlConfig{
		Gamma:        0.99,
		AlphaDistill: 10.0,
		BCWeight:     1.0,
		CriticWeight: 1.0,
		ActorWeight:  1.0,
	}
}

// FqlResult holds Flow BC, Bellman TD critic, and 1-step distilled actor losses
// along with exact analytical gradients returned by FqlStep.
type FqlResult struct {
	BCLoss     float64
	TDTarget   float64
	TDError    float64
	CriticLoss float64
	DistillMSE float64
	ActorLoss  float64
	TotalLoss  float64
	DQPred     float64
	DVPred     []float64
	DA1Step    []float64
}

// FqlStep evaluates one exact 3-term Flow Q-Learning (FQL) step (Flow BC +
// Bellman TD Critic + 1-Step Distilled Actor without ODE BPTT) and computes
// exact analytical gradients. Pass cfg == nil to use Rust's default FqlConfig.
func FqlStep(
	vPred, a0Noise, a1Data, a1Step, aFlowSG, dQDa []float64,
	qPred, reward float64,
	done bool,
	nextTargetQ, q1Step float64,
	cfg *FqlConfig,
) (FqlResult, error) {
	actionDim := len(vPred)
	if actionDim == 0 {
		return FqlResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "fql_step requires non-empty action vectors",
		}
	}
	if len(a0Noise) != actionDim ||
		len(a1Data) != actionDim ||
		len(a1Step) != actionDim ||
		len(aFlowSG) != actionDim ||
		len(dQDa) != actionDim {
		return FqlResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("fql_step action vector lengths must all equal %d (got a0=%d, a1=%d, a1Step=%d, aFlowSG=%d, dQDa=%d)", actionDim, len(a0Noise), len(a1Data), len(a1Step), len(aFlowSG), len(dQDa)),
		}
	}

	var cCfg C.SynopFqlConfig
	var cfgPtr *C.SynopFqlConfig
	if cfg != nil {
		cCfg = C.SynopFqlConfig{
			gamma:         C.double(cfg.Gamma),
			alpha_distill: C.double(cfg.AlphaDistill),
			bc_weight:     C.double(cfg.BCWeight),
			critic_weight: C.double(cfg.CriticWeight),
			actor_weight:  C.double(cfg.ActorWeight),
		}
		cfgPtr = &cCfg
	}

	dVPred := make([]float64, actionDim)
	dA1Step := make([]float64, actionDim)
	var raw C.SynopFqlResult
	err := checkFFI(func() C.SynopStatus {
		return C.synop_fql_step(
			f64Ptr(vPred),
			f64Ptr(a0Noise),
			f64Ptr(a1Data),
			f64Ptr(a1Step),
			f64Ptr(aFlowSG),
			f64Ptr(dQDa),
			C.size_t(actionDim),
			C.double(qPred),
			C.double(reward),
			boolToU8(done),
			C.double(nextTargetQ),
			C.double(q1Step),
			cfgPtr,
			f64Ptr(dVPred),
			f64Ptr(dA1Step),
			&raw,
		)
	})
	if err != nil {
		return FqlResult{}, err
	}
	return FqlResult{
		BCLoss:     float64(raw.bc_loss),
		TDTarget:   float64(raw.td_target),
		TDError:    float64(raw.td_error),
		CriticLoss: float64(raw.critic_loss),
		DistillMSE: float64(raw.distill_mse),
		ActorLoss:  float64(raw.actor_loss),
		TotalLoss:  float64(raw.total_loss),
		DQPred:     float64(raw.d_q_pred),
		DVPred:     dVPred,
		DA1Step:    dA1Step,
	}, nil
}

// Unexported C POD struct size witnesses for ABI layout verification in tests.
func multimodalFrontierCPodSizes() [8]uintptr {
	return [8]uintptr{
		unsafe.Sizeof(C.SynopMeanFlowResult{}),
		unsafe.Sizeof(C.SynopShortcutScfmResult{}),
		unsafe.Sizeof(C.SynopGrpoGuardConfig{}),
		unsafe.Sizeof(C.SynopGrpoGuardResult{}),
		unsafe.Sizeof(C.SynopReinFlowConfig{}),
		unsafe.Sizeof(C.SynopReinFlowResult{}),
		unsafe.Sizeof(C.SynopFqlConfig{}),
		unsafe.Sizeof(C.SynopFqlResult{}),
	}
}
