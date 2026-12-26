package synop

/*
#include "synop/synop_c.h"
*/
import "C"

import "fmt"

// ProperScoringRule selects the strictly proper scoring rule used by RLCD.
type ProperScoringRule uint32

const (
	ScoringLog       ProperScoringRule = C.SYNOP_RL_SCORING_LOG
	ScoringBrier     ProperScoringRule = C.SYNOP_RL_SCORING_BRIER
	ScoringSpherical ProperScoringRule = C.SYNOP_RL_SCORING_SPHERICAL
	ScoringHybrid    ProperScoringRule = C.SYNOP_RL_SCORING_HYBRID
)

// DpoLossKind selects the preference-optimization objective variant in DpoLoss.
type DpoLossKind uint32

const (
	DpoSigmoid DpoLossKind = C.SYNOP_RL_DPO_SIGMOID
	DpoIPO     DpoLossKind = C.SYNOP_RL_DPO_IPO
	DpoCDPO    DpoLossKind = C.SYNOP_RL_DPO_CDPO
	DpoSimPO   DpoLossKind = C.SYNOP_RL_DPO_SIMPO
)

// CalibratedLossResult summarizes an RLCD proper-scoring loss evaluation.
type CalibratedLossResult struct {
	TotalLoss      float64
	ScoringLoss    float64
	NLL            float64
	Brier          float64
	Spherical      float64
	MarginLoss     float64
	KLAnchor       float64
	Confidence     float64
	PredictedClass uint64
	IsCorrect      bool
}

// PolicyLossSummary holds policy surrogate metrics from PPO, CISPO, GSPO, or GRPO.
type PolicyLossSummary struct {
	TotalLoss    float64
	PolicyLoss   float64
	KLLoss       float64
	EntropyBonus float64
	ClipFraction float64
	ApproxKL     float64
}

// PreferenceLossSummary holds metrics from DPO / IPO / cDPO / SimPO preference optimization.
type PreferenceLossSummary struct {
	Loss               float64
	ChosenRewardMean   float64
	RejectedRewardMean float64
	MarginMean         float64
	Accuracy           float64
}

func policySummaryFromC(raw C.SynopRlPolicyLossSummary) PolicyLossSummary {
	return PolicyLossSummary{
		TotalLoss:    float64(raw.total_loss),
		PolicyLoss:   float64(raw.policy_loss),
		KLLoss:       float64(raw.kl_loss),
		EntropyBonus: float64(raw.entropy_bonus),
		ClipFraction: float64(raw.clip_fraction),
		ApproxKL:     float64(raw.approx_kl),
	}
}

// GrpoAdvantages computes group-normalized GRPO advantages for samples partitioned by groupIDs.
func GrpoAdvantages(groupIDs []uint64, rewards []float32, scaleByStd bool, eps float64) ([]float32, error) {
	if len(groupIDs) != len(rewards) {
		return nil, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("groupIDs length %d != rewards length %d", len(groupIDs), len(rewards)),
		}
	}
	n := len(rewards)
	out := make([]float32, n)
	err := checkFFI(func() C.SynopStatus {
		return C.synop_rl_grpo_advantages(
			u64Ptr(groupIDs),
			f32Ptr(rewards),
			C.size_t(n),
			C.bool(scaleByStd),
			C.double(eps),
			f32Ptr(out),
		)
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// CalibratedDecisionLoss evaluates an RLCD strictly proper scoring loss with an
// optional frozen reference KL anchor, returning candidate probabilities, exact
// analytical gradients dL/d(candidateLogits), and the structured loss summary.
// Pass nil or an empty refLogits slice when no KL anchor reference is used.
func CalibratedDecisionLoss(
	candidateLogits []float64,
	refLogits []float64,
	targetClass int,
	rule ProperScoringRule,
	klCoef, temperature float64,
) (probs []float64, dLogits []float64, res CalibratedLossResult, err error) {
	n := len(candidateLogits)
	if n == 0 {
		return nil, nil, CalibratedLossResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: "calibrated_decision_loss requires non-empty candidateLogits",
		}
	}
	if targetClass < 0 {
		return nil, nil, CalibratedLossResult{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("targetClass must be non-negative, got %d", targetClass),
		}
	}
	var refPtr *C.double
	if len(refLogits) > 0 {
		if len(refLogits) != n {
			return nil, nil, CalibratedLossResult{}, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("refLogits length %d != candidateLogits length %d", len(refLogits), n),
			}
		}
		refPtr = f64Ptr(refLogits)
	}

	probs = make([]float64, n)
	dLogits = make([]float64, n)
	var raw C.SynopRlCalibratedLossResult
	err = checkFFI(func() C.SynopStatus {
		return C.synop_rl_calibrated_decision_loss(
			f64Ptr(candidateLogits),
			refPtr,
			C.size_t(n),
			C.size_t(targetClass),
			C.uint32_t(rule),
			C.double(klCoef),
			C.double(temperature),
			f64Ptr(probs),
			f64Ptr(dLogits),
			&raw,
		)
	})
	if err != nil {
		return nil, nil, CalibratedLossResult{}, err
	}
	return probs, dLogits, CalibratedLossResult{
		TotalLoss:      float64(raw.total_loss),
		ScoringLoss:    float64(raw.scoring_loss),
		NLL:            float64(raw.nll),
		Brier:          float64(raw.brier),
		Spherical:      float64(raw.spherical),
		MarginLoss:     float64(raw.margin_loss),
		KLAnchor:       float64(raw.kl_anchor),
		Confidence:     float64(raw.confidence),
		PredictedClass: uint64(raw.predicted_class),
		IsCorrect:      raw.is_correct != 0,
	}, nil
}

// RlcdReward computes a bounded strictly proper RLCD reward in [0.0, 1.0] for targetClass.
func RlcdReward(probs []float64, targetClass int, rule ProperScoringRule) (float64, error) {
	if len(probs) == 0 {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: "rlcd_reward requires non-empty probs",
		}
	}
	if targetClass < 0 {
		return 0, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("targetClass must be non-negative, got %d", targetClass),
		}
	}
	var out C.double
	err := checkFFI(func() C.SynopStatus {
		return C.synop_rl_rlcd_reward(
			f64Ptr(probs),
			C.size_t(len(probs)),
			C.size_t(targetClass),
			C.uint32_t(rule),
			&out,
		)
	})
	if err != nil {
		return 0, err
	}
	return float64(out), nil
}

// PpoClipLossMasked computes the masked PPO-Clip surrogate loss and per-token
// gradients wrt newLogp where mask[i] > 0 marks active assistant tokens.
func PpoClipLossMasked(newLogp, oldLogp, advantages, mask []float32, clipEps float64) (grads []float32, summary PolicyLossSummary, err error) {
	n := len(newLogp)
	if len(oldLogp) != n || len(advantages) != n || len(mask) != n {
		return nil, PolicyLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("ppo_clip_loss_masked input slice lengths must match (got %d, %d, %d, %d)", len(newLogp), len(oldLogp), len(advantages), len(mask)),
		}
	}
	if n == 0 {
		return nil, PolicyLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: "ppo_clip_loss_masked requires non-empty input slices",
		}
	}
	grads = make([]float32, n)
	var raw C.SynopRlPolicyLossSummary
	err = checkFFI(func() C.SynopStatus {
		return C.synop_rl_ppo_clip_loss_masked(
			f32Ptr(newLogp),
			f32Ptr(oldLogp),
			f32Ptr(advantages),
			f32Ptr(mask),
			C.size_t(n),
			C.double(clipEps),
			f32Ptr(grads),
			&raw,
		)
	})
	if err != nil {
		return nil, PolicyLossSummary{}, err
	}
	return grads, policySummaryFromC(raw), nil
}

// CispoLossMasked computes the masked CISPO surrogate loss with asymmetric clip
// bounds (clipEpsLow, clipEpsHigh) and per-token gradients wrt newLogp.
func CispoLossMasked(newLogp, oldLogp, advantages, mask []float32, clipEpsLow, clipEpsHigh float64) (grads []float32, summary PolicyLossSummary, err error) {
	n := len(newLogp)
	if len(oldLogp) != n || len(advantages) != n || len(mask) != n {
		return nil, PolicyLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("cispo_loss_masked input slice lengths must match (got %d, %d, %d, %d)", len(newLogp), len(oldLogp), len(advantages), len(mask)),
		}
	}
	if n == 0 {
		return nil, PolicyLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: "cispo_loss_masked requires non-empty input slices",
		}
	}
	grads = make([]float32, n)
	var raw C.SynopRlPolicyLossSummary
	err = checkFFI(func() C.SynopStatus {
		return C.synop_rl_cispo_loss_masked(
			f32Ptr(newLogp),
			f32Ptr(oldLogp),
			f32Ptr(advantages),
			f32Ptr(mask),
			C.size_t(n),
			C.double(clipEpsLow),
			C.double(clipEpsHigh),
			f32Ptr(grads),
			&raw,
		)
	})
	if err != nil {
		return nil, PolicyLossSummary{}, err
	}
	return grads, policySummaryFromC(raw), nil
}

// GspoLossMasked computes the masked GSPO sequence-level surrogate loss over
// packed sequences whose lengths are specified in seqLens.
func GspoLossMasked(newLogp, oldLogp, advantages, mask []float32, seqLens []int, clipEps float64) (grads []float32, summary PolicyLossSummary, err error) {
	n := len(newLogp)
	if len(oldLogp) != n || len(advantages) != n || len(mask) != n {
		return nil, PolicyLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("gspo_loss_masked input slice lengths must match (got %d, %d, %d, %d)", len(newLogp), len(oldLogp), len(advantages), len(mask)),
		}
	}
	if len(seqLens) == 0 {
		return nil, PolicyLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: "gspo_loss_masked requires non-empty seqLens",
		}
	}
	totalLen := 0
	for i, sl := range seqLens {
		if sl <= 0 {
			return nil, PolicyLossSummary{}, &Error{
				Status:  StatusInvalidArg,
				Message: fmt.Sprintf("gspo_loss_masked: seqLens[%d] must be > 0, got %d", i, sl),
			}
		}
		totalLen += sl
	}
	if totalLen != n {
		return nil, PolicyLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("gspo_loss_masked: sum(seqLens)=%d != token slice length %d", totalLen, n),
		}
	}
	cSeqLens, err := intsToSizeT(seqLens, "seqLens")
	if err != nil {
		return nil, PolicyLossSummary{}, err
	}

	grads = make([]float32, n)
	var raw C.SynopRlPolicyLossSummary
	err = checkFFI(func() C.SynopStatus {
		return C.synop_rl_gspo_loss_masked(
			f32Ptr(newLogp),
			f32Ptr(oldLogp),
			f32Ptr(advantages),
			f32Ptr(mask),
			sizeTPtr(cSeqLens),
			C.size_t(len(cSeqLens)),
			C.double(clipEps),
			f32Ptr(grads),
			&raw,
		)
	})
	if err != nil {
		return nil, PolicyLossSummary{}, err
	}
	return grads, policySummaryFromC(raw), nil
}

// DpoLoss evaluates DPO, IPO, cDPO, or SimPO preference loss and returns exact
// chosen/rejected log-probability gradients plus the preference summary.
// refChosenLogp and refRejectedLogp may be nil for reference-free variants such as SimPO.
func DpoLoss(
	policyChosenLogp, policyRejectedLogp []float32,
	refChosenLogp, refRejectedLogp []float32,
	beta float64,
	kind DpoLossKind,
	labelSmoothing, simpoGamma float64,
) (chosenGrads []float32, rejectedGrads []float32, summary PreferenceLossSummary, err error) {
	n := len(policyChosenLogp)
	if len(policyRejectedLogp) != n {
		return nil, nil, PreferenceLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("dpo_loss chosen length %d != rejected length %d", len(policyChosenLogp), len(policyRejectedLogp)),
		}
	}
	if len(refChosenLogp) > 0 && len(refChosenLogp) != n {
		return nil, nil, PreferenceLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("dpo_loss refChosenLogp length %d != %d", len(refChosenLogp), n),
		}
	}
	if len(refRejectedLogp) > 0 && len(refRejectedLogp) != n {
		return nil, nil, PreferenceLossSummary{}, &Error{
			Status:  StatusInvalidArg,
			Message: fmt.Sprintf("dpo_loss refRejectedLogp length %d != %d", len(refRejectedLogp), n),
		}
	}

	chosenGrads = make([]float32, n)
	rejectedGrads = make([]float32, n)
	var raw C.SynopRlPreferenceLossSummary
	err = checkFFI(func() C.SynopStatus {
		return C.synop_rl_dpo_loss(
			f32Ptr(policyChosenLogp),
			f32Ptr(policyRejectedLogp),
			f32Ptr(refChosenLogp),
			f32Ptr(refRejectedLogp),
			C.size_t(n),
			C.double(beta),
			C.uint32_t(kind),
			C.double(labelSmoothing),
			C.double(simpoGamma),
			&raw,
			f32Ptr(chosenGrads),
			f32Ptr(rejectedGrads),
		)
	})
	if err != nil {
		return nil, nil, PreferenceLossSummary{}, err
	}
	return chosenGrads, rejectedGrads, PreferenceLossSummary{
		Loss:               float64(raw.loss),
		ChosenRewardMean:   float64(raw.chosen_reward_mean),
		RejectedRewardMean: float64(raw.rejected_reward_mean),
		MarginMean:         float64(raw.margin_mean),
		Accuracy:           float64(raw.accuracy),
	}, nil
}
