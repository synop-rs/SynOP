package synop

/*
#include "synop/synop_c.h"
*/
import "C"

import (
	"fmt"
	"io"
	"math"
	"runtime"
	"unsafe"
)

// EscalationReason is a bitmask describing why a System-1 prediction was
// escalated to System-2 reasoning.
type EscalationReason uint8

const (
	EscalateLowConfidence          EscalationReason = C.SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE
	EscalateNarrowMargin           EscalationReason = C.SYNOP_SERVE_ESCALATE_NARROW_MARGIN
	EscalateHighEntropy            EscalationReason = C.SYNOP_SERVE_ESCALATE_HIGH_ENTROPY
	EscalateHighOrdinalDispersion  EscalationReason = C.SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION
)

// HasLowConfidence reports whether the low-confidence trigger bit is set.
func (r EscalationReason) HasLowConfidence() bool {
	return (r & EscalateLowConfidence) != 0
}

// HasNarrowMargin reports whether the narrow-margin trigger bit is set.
func (r EscalationReason) HasNarrowMargin() bool {
	return (r & EscalateNarrowMargin) != 0
}

// HasHighEntropy reports whether the high-entropy trigger bit is set.
func (r EscalationReason) HasHighEntropy() bool {
	return (r & EscalateHighEntropy) != 0
}

// HasHighOrdinalDispersion reports whether the high-ordinal-dispersion trigger bit is set.
func (r EscalationReason) HasHighOrdinalDispersion() bool {
	return (r & EscalateHighOrdinalDispersion) != 0
}

// CalibrationMetrics holds exact multi-class calibration statistics.
type CalibrationMetrics struct {
	SampleCount    uint64
	Accuracy       float64
	MeanConfidence float64
	ECE            float64
	MCE            float64
	BrierScore     float64
	NLL            float64
}

// DecisionSummary summarizes a calibrated choice or ordinal decision evaluation.
type DecisionSummary struct {
	BestIndex         uint64
	Confidence        float64
	Margin            float64
	Entropy           float64
	NormalizedEntropy float64
	ExpectedScore     float64
}

// EscalationResult holds the outcome of evaluating the System-1 -> System-2 gate.
type EscalationResult struct {
	FastAccepted      bool
	Reasons           EscalationReason
	Confidence        float64
	Margin            float64
	NormalizedEntropy float64
}

// HasLowConfidence reports whether escalation triggered due to low confidence.
func (r EscalationResult) HasLowConfidence() bool {
	return r.Reasons.HasLowConfidence()
}

// HasNarrowMargin reports whether escalation triggered due to a narrow top-2 margin.
func (r EscalationResult) HasNarrowMargin() bool {
	return r.Reasons.HasNarrowMargin()
}

// HasHighEntropy reports whether escalation triggered due to high normalized entropy.
func (r EscalationResult) HasHighEntropy() bool {
	return r.Reasons.HasHighEntropy()
}

// HasHighOrdinalDispersion reports whether escalation triggered due to high ordinal dispersion.
func (r EscalationResult) HasHighOrdinalDispersion() bool {
	return r.Reasons.HasHighOrdinalDispersion()
}

// DecodeBucketStats records capture and replay counters for a single decode graph bucket.
type DecodeBucketStats struct {
	ReplayCount        uint64
	EagerFallbackCount uint64
	BucketSize         uint32
	Captured           bool
}

// ScoreDecisionCandidates evaluates temperature-scaled categorical or ordinal decision
// probabilities and summary statistics from raw candidate log-scores.
// Pass nil or an empty ordinalLevels slice to evaluate a Choice primitive; pass a slice
// matching len(rawLogScores) to evaluate an OrdinalScore primitive with ExpectedScore.
func ScoreDecisionCandidates(rawLogScores []float64, temperature float64, ordinalLevels []float64) ([]float64, DecisionSummary, error) {
	n := len(rawLogScores)
	if n < 2 {
		return nil, DecisionSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("score_decision_candidates requires at least 2 candidates, got %d", n),
		}
	}
	var ordPtr *C.double
	if len(ordinalLevels) > 0 {
		if len(ordinalLevels) != n {
			return nil, DecisionSummary{}, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("ordinalLevels length %d does not match rawLogScores length %d", len(ordinalLevels), n),
			}
		}
		ordPtr = f64Ptr(ordinalLevels)
	}

	probs := make([]float64, n)
	var rawSummary C.SynopServeDecisionSummary
	err := checkFFI(func() C.SynopStatus {
		return C.synop_serve_score_decision_candidates(
			f64Ptr(rawLogScores),
			C.size_t(n),
			C.double(temperature),
			ordPtr,
			f64Ptr(probs),
			&rawSummary,
		)
	})
	if err != nil {
		return nil, DecisionSummary{}, err
	}
	return probs, DecisionSummary{
		BestIndex:         uint64(rawSummary.best_index),
		Confidence:        float64(rawSummary.confidence),
		Margin:            float64(rawSummary.margin),
		Entropy:           float64(rawSummary.entropy),
		NormalizedEntropy: float64(rawSummary.normalized_entropy),
		ExpectedScore:     float64(rawSummary.expected_score),
	}, nil
}

// ComputeCalibrationMetrics computes multi-class accuracy, confidence, ECE, MCE,
// Brier score, and NLL over row-major probsFlat[numSamples * numClasses].
func ComputeCalibrationMetrics(probsFlat []float64, numSamples, numClasses int, targets []int, numBins int) (CalibrationMetrics, error) {
	if numSamples <= 0 || numClasses <= 0 {
		return CalibrationMetrics{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("numSamples and numClasses must be > 0 (got %dx%d)", numSamples, numClasses),
		}
	}
	if numBins < 0 {
		return CalibrationMetrics{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("numBins must be non-negative, got %d", numBins),
		}
	}
	if len(probsFlat) != numSamples*numClasses {
		return CalibrationMetrics{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("probsFlat length %d != numSamples*numClasses (%d)", len(probsFlat), numSamples*numClasses),
		}
	}
	if len(targets) != numSamples {
		return CalibrationMetrics{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("targets length %d != numSamples (%d)", len(targets), numSamples),
		}
	}
	cTargets, err := intsToSizeT(targets, "targets")
	if err != nil {
		return CalibrationMetrics{}, err
	}

	var raw C.SynopServeCalibrationMetrics
	err = checkFFI(func() C.SynopStatus {
		return C.synop_serve_compute_calibration_metrics(
			f64Ptr(probsFlat),
			C.size_t(numSamples),
			C.size_t(numClasses),
			sizeTPtr(cTargets),
			C.size_t(numBins),
			&raw,
		)
	})
	if err != nil {
		return CalibrationMetrics{}, err
	}
	return CalibrationMetrics{
		SampleCount:    uint64(raw.sample_count),
		Accuracy:       float64(raw.accuracy),
		MeanConfidence: float64(raw.mean_confidence),
		ECE:            float64(raw.ece),
		MCE:            float64(raw.mce),
		BrierScore:     float64(raw.brier_score),
		NLL:            float64(raw.nll),
	}, nil
}

// FitTemperatureNewton fits the optimal positive temperature T > 0 minimizing exact
// multi-class NLL via damped Newton-Raphson with Armijo backtracking.
func FitTemperatureNewton(logitsFlat []float64, numSamples, numClasses int, targets []int, maxIters int) (float64, error) {
	if numSamples <= 0 || numClasses < 2 {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("fit_temperature_newton requires numSamples > 0 and numClasses >= 2 (got %dx%d)", numSamples, numClasses),
		}
	}
	if maxIters < 0 {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("maxIters must be non-negative, got %d", maxIters),
		}
	}
	if len(logitsFlat) != numSamples*numClasses {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("logitsFlat length %d != numSamples*numClasses (%d)", len(logitsFlat), numSamples*numClasses),
		}
	}
	if len(targets) != numSamples {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("targets length %d != numSamples (%d)", len(targets), numSamples),
		}
	}
	cTargets, err := intsToSizeT(targets, "targets")
	if err != nil {
		return 0, err
	}

	var fitted C.double
	err = checkFFI(func() C.SynopStatus {
		return C.synop_serve_fit_temperature_newton(
			f64Ptr(logitsFlat),
			C.size_t(numSamples),
			C.size_t(numClasses),
			sizeTPtr(cTargets),
			C.size_t(maxIters),
			&fitted,
		)
	})
	if err != nil {
		return 0, err
	}
	return float64(fitted), nil
}

// EvaluateEscalationGate evaluates the System-1 -> System-2 confidence-bounded
// escalation policy on a categorical probability vector probs.
func EvaluateEscalationGate(probs []float64, minConfidence, minMargin, maxNormalizedEntropy float64) (EscalationResult, error) {
	if len(probs) == 0 {
		return EscalationResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "evaluate_escalation_gate requires non-empty probs",
		}
	}
	var raw C.SynopServeEscalationResult
	err := checkFFI(func() C.SynopStatus {
		return C.synop_serve_evaluate_escalation_gate(
			f64Ptr(probs),
			C.size_t(len(probs)),
			C.double(minConfidence),
			C.double(minMargin),
			C.double(maxNormalizedEntropy),
			&raw,
		)
	})
	if err != nil {
		return EscalationResult{}, err
	}
	return EscalationResult{
		FastAccepted:      raw.fast_accepted != 0,
		Reasons:           EscalationReason(raw.reason_bits),
		Confidence:        float64(raw.confidence),
		Margin:            float64(raw.margin),
		NormalizedEntropy: float64(raw.normalized_entropy),
	}, nil
}

// DecodeGraphBucketRunner manages captured CUDA/device graph decode batch buckets
// for low-latency serving. Call Close when finished.
type DecodeGraphBucketRunner struct {
	ptr *C.SynopServeDecodeBucketRunnerHandle
}

var _ io.Closer = (*DecodeGraphBucketRunner)(nil)

// NewDecodeGraphBucketRunner creates a decode graph bucket runner.
// Pass nil or an empty slice to use SynOP's default power-of-two decode buckets.
func NewDecodeGraphBucketRunner(buckets []int) (*DecodeGraphBucketRunner, error) {
	cBuckets, err := intsToUint32(buckets, "buckets")
	if err != nil {
		return nil, err
	}
	var raw *C.SynopServeDecodeBucketRunnerHandle
	err = checkFFI(func() C.SynopStatus {
		return C.synop_serve_decode_bucket_runner_new(
			u32Ptr(cBuckets),
			C.size_t(len(cBuckets)),
			&raw,
		)
	})
	if err != nil {
		return nil, err
	}
	r := &DecodeGraphBucketRunner{ptr: raw}
	runtime.SetFinalizer(r, (*DecodeGraphBucketRunner).Close)
	return r, nil
}

func (r *DecodeGraphBucketRunner) handle() (*C.SynopServeDecodeBucketRunnerHandle, error) {
	if r == nil || r.ptr == nil {
		return nil, &Error{
			Status:  StatusNullPointer,
			Message: "decode graph bucket runner handle is nil or closed",
		}
	}
	return r.ptr, nil
}

// SelectBucket returns the smallest configured bucket >= batch.
// The boolean return value is false when batch exceeds the largest bucket.
func (r *DecodeGraphBucketRunner) SelectBucket(batch int) (int, bool, error) {
	if batch < 0 || uint64(batch) > math.MaxUint32 {
		return 0, false, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("batch must fit in uint32, got %d", batch),
		}
	}
	h, err := r.handle()
	if err != nil {
		return 0, false, err
	}
	defer runtime.KeepAlive(r)

	var outBucket C.uint32_t
	var outFound C.bool
	err = checkFFI(func() C.SynopStatus {
		return C.synop_serve_decode_bucket_select(h, C.uint32_t(batch), &outBucket, &outFound)
	})
	if err != nil {
		return 0, false, err
	}
	return int(outBucket), bool(outFound), nil
}

// MarkCaptured marks the specified decode bucket size as graph-captured.
func (r *DecodeGraphBucketRunner) MarkCaptured(bucket int) error {
	if bucket < 0 || uint64(bucket) > math.MaxUint32 {
		return &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("bucket must fit in uint32, got %d", bucket),
		}
	}
	h, err := r.handle()
	if err != nil {
		return err
	}
	defer runtime.KeepAlive(r)

	return checkFFI(func() C.SynopStatus {
		return C.synop_serve_decode_bucket_mark_captured(h, C.uint32_t(bucket))
	})
}

// SnapshotStats returns per-bucket capture and replay counters.
func (r *DecodeGraphBucketRunner) SnapshotStats() ([]DecodeBucketStats, error) {
	h, err := r.handle()
	if err != nil {
		return nil, err
	}
	defer runtime.KeepAlive(r)

	var count C.size_t
	err = checkFFI(func() C.SynopStatus {
		return C.synop_serve_decode_bucket_snapshot_stats(h, nil, 0, &count)
	})
	if err != nil {
		return nil, err
	}
	if count == 0 {
		return []DecodeBucketStats{}, nil
	}

	raw := make([]C.SynopServeDecodeBucketStats, int(count))
	var actualLen C.size_t
	err = checkFFI(func() C.SynopStatus {
		return C.synop_serve_decode_bucket_snapshot_stats(
			h,
			(*C.SynopServeDecodeBucketStats)(unsafe.Pointer(&raw[0])),
			C.size_t(len(raw)),
			&actualLen,
		)
	})
	if err != nil {
		return nil, err
	}

	out := make([]DecodeBucketStats, int(actualLen))
	for i := 0; i < int(actualLen); i++ {
		out[i] = DecodeBucketStats{
			ReplayCount:        uint64(raw[i].replay_count),
			EagerFallbackCount: uint64(raw[i].eager_fallback_count),
			BucketSize:         uint32(raw[i].bucket_size),
			Captured:           raw[i].captured != 0,
		}
	}
	return out, nil
}

// Close releases the underlying native decode bucket runner handle idempotently.
func (r *DecodeGraphBucketRunner) Close() error {
	if r == nil || r.ptr == nil {
		return nil
	}
	ptr := r.ptr
	r.ptr = nil
	runtime.SetFinalizer(r, nil)
	C.synop_serve_decode_bucket_runner_free(ptr)
	return nil
}

// DLoopConfidenceMetric selects how NAVER DLoop aggregates drafted token
// probabilities into a single stage confidence score.
type DLoopConfidenceMetric uint32

const (
	DLoopSumLogProb  DLoopConfidenceMetric = C.SYNOP_NN_DLOOP_SUM_LOG_PROB
	DLoopMeanLogProb DLoopConfidenceMetric = C.SYNOP_NN_DLOOP_MEAN_LOG_PROB
	DLoopProductProb DLoopConfidenceMetric = C.SYNOP_NN_DLOOP_PRODUCT_PROB
)

// DLoopStageConfidence computes the NAVER DLoop stage confidence over drafted
// token probabilities probs using the specified aggregation metric.
func DLoopStageConfidence(probs []float32, metric DLoopConfidenceMetric) (float32, error) {
	if len(probs) == 0 {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: "dloop_stage_confidence requires non-empty probs",
		}
	}
	var score C.float
	err := checkFFI(func() C.SynopStatus {
		return C.synop_nn_dloop_stage_confidence(
			f32Ptr(probs),
			C.size_t(len(probs)),
			C.uint32_t(metric),
			&score,
		)
	})
	if err != nil {
		return 0, err
	}
	return float32(score), nil
}

// RecurrentKvCacheMode selects the KV-cache slot policy for recurrent or
// elastic-depth transformer layers (e.g., Dory 2.0 LastLoop vs PerLoop).
type RecurrentKvCacheMode uint32

const (
	RecurrentKvPerLoop  RecurrentKvCacheMode = C.SYNOP_SERVE_RECURRENT_KV_PER_LOOP
	RecurrentKvLastLoop RecurrentKvCacheMode = C.SYNOP_SERVE_RECURRENT_KV_LAST_LOOP
)

// RecurrentKvEffectiveSlots resolves the effective KV-cache loop slot count
// for mode given maxLoops >= 1.
func RecurrentKvEffectiveSlots(mode RecurrentKvCacheMode, maxLoops int) (int, error) {
	if maxLoops < 0 {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("recurrent_kv_effective_slots requires maxLoops >= 1, got %d", maxLoops),
		}
	}
	var outSlots C.size_t
	err := checkFFI(func() C.SynopStatus {
		return C.synop_serve_recurrent_kv_effective_slots(
			C.uint32_t(mode),
			C.size_t(maxLoops),
			&outSlots,
		)
	})
	if err != nil {
		return 0, err
	}
	return int(outSlots), nil
}
