#ifndef SYNOP_RL_HPP_
#define SYNOP_RL_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "synop/expected.hpp"
#include "synop/synop_c.h"
#include "synop/synop_c_rl.h"

namespace synop::rl {

// ============================================================================
// Strongly-Typed Enums & C++20 Value Results
// ============================================================================

enum class KlKind : uint32_t {
    K1 = SYNOP_RL_KL_K1,
    K2 = SYNOP_RL_KL_K2,
    K3 = SYNOP_RL_KL_K3,
};

enum class DpoKind : uint32_t {
    Sigmoid = SYNOP_RL_DPO_SIGMOID,
    Ipo = SYNOP_RL_DPO_IPO,
    Cdpo = SYNOP_RL_DPO_CDPO,
    SimPo = SYNOP_RL_DPO_SIMPO,
};

enum class OpdMode : uint32_t {
    ReverseKl = SYNOP_RL_OPD_REVERSE_KL,
    ForwardKl = SYNOP_RL_OPD_FORWARD_KL,
    JensenShannon = SYNOP_RL_OPD_JSD,
    SkewKl = SYNOP_RL_OPD_SKEW_KL,
};

enum class ProperScoringRule : uint32_t {
    Log = SYNOP_RL_SCORING_LOG,
    Brier = SYNOP_RL_SCORING_BRIER,
    Spherical = SYNOP_RL_SCORING_SPHERICAL,
    Hybrid = SYNOP_RL_SCORING_HYBRID,
};

struct CalibratedDecisionLossOutput {
    SynopRlCalibratedLossResult summary{};
    std::vector<double> probs;
    std::vector<double> d_logits;
};

static_assert(
    sizeof(SynopRlCalibratedLossResult) == 80 && alignof(SynopRlCalibratedLossResult) == 8,
    "SynopRlCalibratedLossResult ABI layout mismatch"
);

enum class DepthDistillationMode : uint32_t {
    Ladder = SYNOP_DISTILL_MODE_LADDER,
    TopTeacher = SYNOP_DISTILL_MODE_TOP_TEACHER,
};

enum class DepthDistillationDivergence : uint32_t {
    ForwardKl = SYNOP_DISTILL_DIV_FORWARD_KL,
    ReverseKl = SYNOP_DISTILL_DIV_REVERSE_KL,
    JensenShannon = SYNOP_DISTILL_DIV_JENSEN_SHANNON,
    SkewKl = SYNOP_DISTILL_DIV_SKEW_KL,
};

struct DepthDistillationStepOutput {
    SynopDepthDistillationResult summary{};
    std::vector<double> d_student_logits;
};

static_assert(
    sizeof(SynopDepthDistillationResult) == 56 && alignof(SynopDepthDistillationResult) == 8,
    "SynopDepthDistillationResult ABI layout mismatch"
);

struct MeanFlowStepOutput {
    SynopMeanFlowResult summary{};
    std::vector<double> u_target;
    std::vector<double> d_u_pred;
};

struct ShortcutScfmStepOutput {
    SynopShortcutScfmResult summary{};
    std::vector<double> s_target;
    std::vector<double> d_s_2d;
    std::optional<std::vector<double>> d_s_base;
};

struct GrpoGuardRatioOutput {
    SynopGrpoGuardResult summary{};
    std::vector<double> normalized_log_ratios;
    std::vector<double> unclipped_ratios;
    std::vector<double> regulated_ratios;
};

struct ReinFlowStepOutput {
    SynopReinFlowResult summary{};
    std::vector<double> per_step_log_probs;
    std::vector<double> d_mu_flat;
    std::vector<double> d_log_sigma_flat;
};

struct FqlStepOutput {
    SynopFqlResult summary{};
    std::vector<double> d_v_pred;
    std::vector<double> d_a_1step;
};

static_assert(
    sizeof(SynopMeanFlowResult) == 64 && alignof(SynopMeanFlowResult) == 8,
    "SynopMeanFlowResult ABI layout mismatch"
);
static_assert(
    sizeof(SynopShortcutScfmResult) == 48 && alignof(SynopShortcutScfmResult) == 8,
    "SynopShortcutScfmResult ABI layout mismatch"
);
static_assert(
    sizeof(SynopGrpoGuardConfig) == 40 && alignof(SynopGrpoGuardConfig) == 8,
    "SynopGrpoGuardConfig ABI layout mismatch"
);
static_assert(
    sizeof(SynopGrpoGuardResult) == 32 && alignof(SynopGrpoGuardResult) == 8,
    "SynopGrpoGuardResult ABI layout mismatch"
);
static_assert(
    sizeof(SynopReinFlowConfig) == 56 && alignof(SynopReinFlowConfig) == 8,
    "SynopReinFlowConfig ABI layout mismatch"
);
static_assert(
    sizeof(SynopReinFlowResult) == 64 && alignof(SynopReinFlowResult) == 8,
    "SynopReinFlowResult ABI layout mismatch"
);
static_assert(
    sizeof(SynopFqlConfig) == 40 && alignof(SynopFqlConfig) == 8,
    "SynopFqlConfig ABI layout mismatch"
);
static_assert(
    sizeof(SynopFqlResult) == 64 && alignof(SynopFqlResult) == 8,
    "SynopFqlResult ABI layout mismatch"
);

struct GaeResult {
    std::vector<float> advantages;
    std::vector<float> returns;
};

struct PolicyLossResult {
    SynopRlPolicyLossSummary summary{};
    std::vector<float> log_prob_grads;
};

struct PreferenceLossResult {
    SynopRlPreferenceLossSummary summary{};
    std::vector<float> chosen_grads;
    std::vector<float> rejected_grads;
};

struct ScalarGradResult {
    double loss{0.0};
    std::vector<float> grads;
};

struct OpdLossResult {
    SynopRlOpdLossSummary summary{};
    std::vector<float> student_log_prob_grads;
};

struct DiffusionDpoResult {
    SynopRlDiffusionDpoSummary summary{};
    std::vector<float> winner_grads;
    std::vector<float> loser_grads;
};

// ============================================================================
// 0. Core Stage-0 Compatible Wrappers (`synop_c.h` Symbols)
// ============================================================================

[[nodiscard]] inline Expected<SynopGrpoLossResult> grpo_loss(
    std::span<const float> policy_log_probs,
    std::span<const float> old_log_probs,
    std::span<const float> advantages,
    std::span<const float> ref_log_probs = {},
    double clip_low = 0.2,
    double clip_high = 0.2,
    double kl_beta = 0.04
) noexcept {
    if (policy_log_probs.size() != old_log_probs.size() ||
        policy_log_probs.size() != advantages.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "grpo_loss slice length mismatch");
    }
    const float* ref_ptr = nullptr;
    if (!ref_log_probs.empty()) {
        if (ref_log_probs.size() != policy_log_probs.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ref_log_probs length mismatch");
        }
        ref_ptr = ref_log_probs.data();
    }
    SynopGrpoLossResult res{};
    const SynopStatus st = synop_rl_grpo_loss(
        policy_log_probs.data(),
        old_log_probs.data(),
        ref_ptr,
        advantages.data(),
        policy_log_probs.size(),
        clip_low,
        clip_high,
        kl_beta,
        &res
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<double> opd_divergence_loss(
    std::span<const float> student_log_probs,
    std::span<const float> teacher_log_probs,
    OpdMode mode = OpdMode::ReverseKl
) noexcept {
    if (student_log_probs.size() != teacher_log_probs.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "opd_divergence_loss length mismatch");
    }
    if (mode == OpdMode::SkewKl) {
        SynopRlOpdLossSummary summary{};
        const SynopStatus st = synop_rl_opd_divergence_loss_ex(
            student_log_probs.data(),
            teacher_log_probs.data(),
            nullptr,
            student_log_probs.size(),
            SYNOP_RL_OPD_SKEW_KL,
            0.5,
            0.1,
            &summary,
            nullptr
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return summary.loss;
    }
    double loss = 0.0;
    const SynopStatus st = synop_rl_opd_divergence_loss(
        student_log_probs.data(),
        teacher_log_probs.data(),
        student_log_probs.size(),
        static_cast<uint32_t>(mode),
        &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

// ============================================================================
// 1. Advantages & Returns
// ============================================================================

[[nodiscard]] inline Expected<std::vector<float>> grpo_advantages(
    std::span<const uint64_t> group_ids,
    std::span<const float> rewards,
    bool scale_by_std = true,
    double eps = 1e-6
) {
    if (group_ids.size() != rewards.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "grpo_advantages length mismatch");
    }
    std::vector<float> out(rewards.size(), 0.0f);
    const SynopStatus st = synop_rl_grpo_advantages(
        group_ids.data(),
        rewards.data(),
        rewards.size(),
        scale_by_std,
        eps,
        out.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> dr_grpo_advantages(
    std::span<const uint64_t> group_ids,
    std::span<const float> rewards
) {
    return grpo_advantages(group_ids, rewards, false, 1e-6);
}

[[nodiscard]] inline Expected<std::vector<float>> rloo_advantages(
    std::span<const uint64_t> group_ids,
    std::span<const float> rewards
) {
    if (group_ids.size() != rewards.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "rloo_advantages length mismatch");
    }
    std::vector<float> out(rewards.size(), 0.0f);
    const SynopStatus st = synop_rl_rloo_advantages(
        group_ids.data(),
        rewards.data(),
        rewards.size(),
        out.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<GaeResult> gae_advantages(
    std::span<const float> rewards,
    std::span<const float> values,
    std::span<const uint8_t> dones,
    float last_value = 0.0f,
    double gamma = 0.99,
    double gae_lambda = 0.95,
    bool normalize = true
) {
    if (rewards.size() != values.size() || rewards.size() != dones.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "gae_advantages length mismatch");
    }
    GaeResult res{};
    res.advantages.resize(rewards.size(), 0.0f);
    res.returns.resize(rewards.size(), 0.0f);
    const SynopStatus st = synop_rl_gae_advantages(
        rewards.data(),
        values.data(),
        dones.data(),
        rewards.size(),
        last_value,
        gamma,
        gae_lambda,
        normalize,
        res.advantages.data(),
        res.returns.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<std::vector<float>> monte_carlo_returns(
    std::span<const float> rewards,
    std::span<const uint8_t> dones,
    double gamma = 0.99
) {
    if (rewards.size() != dones.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "monte_carlo_returns length mismatch");
    }
    std::vector<float> out(rewards.size(), 0.0f);
    const SynopStatus st = synop_rl_monte_carlo_returns(
        rewards.data(), dones.data(), rewards.size(), gamma, out.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<std::vector<float>> n_step_td_targets(
    std::span<const float> rewards,
    std::span<const uint8_t> dones,
    std::span<const float> bootstrap_values,
    double gamma = 0.99,
    size_t n_step = 3
) {
    if (rewards.size() != dones.size() || rewards.size() != bootstrap_values.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "n_step_td_targets length mismatch");
    }
    std::vector<float> out(rewards.size(), 0.0f);
    const SynopStatus st = synop_rl_n_step_td_targets(
        rewards.data(),
        dones.data(),
        bootstrap_values.data(),
        rewards.size(),
        gamma,
        n_step,
        out.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

// ============================================================================
// 2. Policy / Preference / LLM / SFT / Reward Modeling
// ============================================================================

[[nodiscard]] inline Expected<double> kl_divergence(
    double log_pi,
    double log_ref,
    KlKind kind = KlKind::K3
) noexcept {
    double out = 0.0;
    const SynopStatus st =
        synop_rl_kl_divergence(log_pi, log_ref, static_cast<uint32_t>(kind), &out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<PolicyLossResult> ppo_clip_loss(
    std::span<const float> new_log_probs,
    std::span<const float> old_log_probs,
    std::span<const float> advantages,
    double clip_low = 0.2,
    double clip_high = 0.2,
    double entropy_coef = 0.0,
    std::span<const float> ref_log_probs = {},
    double kl_coef = 0.0,
    KlKind kl_kind = KlKind::K3
) {
    if (new_log_probs.size() != old_log_probs.size() ||
        new_log_probs.size() != advantages.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ppo_clip_loss length mismatch");
    }
    const float* ref_ptr = nullptr;
    if (!ref_log_probs.empty()) {
        if (ref_log_probs.size() != new_log_probs.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ref_log_probs length mismatch");
        }
        ref_ptr = ref_log_probs.data();
    }
    PolicyLossResult res{};
    res.log_prob_grads.resize(new_log_probs.size(), 0.0f);
    const SynopStatus st = synop_rl_ppo_clip_loss(
        new_log_probs.data(),
        old_log_probs.data(),
        advantages.data(),
        new_log_probs.size(),
        clip_low,
        clip_high,
        entropy_coef,
        ref_ptr,
        kl_coef,
        static_cast<uint32_t>(kl_kind),
        &res.summary,
        res.log_prob_grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<PolicyLossResult> grpo_loss_ex(
    std::span<const float> new_log_probs,
    std::span<const float> old_log_probs,
    std::span<const float> advantages,
    std::span<const float> ref_log_probs = {},
    double clip_low = 0.2,
    double clip_high = 0.2,
    double kl_beta = 0.04,
    KlKind kl_kind = KlKind::K3
) {
    if (new_log_probs.size() != old_log_probs.size() ||
        new_log_probs.size() != advantages.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "grpo_loss_ex length mismatch");
    }
    const float* ref_ptr = nullptr;
    if (!ref_log_probs.empty()) {
        if (ref_log_probs.size() != new_log_probs.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ref_log_probs length mismatch");
        }
        ref_ptr = ref_log_probs.data();
    }
    PolicyLossResult res{};
    res.log_prob_grads.resize(new_log_probs.size(), 0.0f);
    const SynopStatus st = synop_rl_grpo_loss_ex(
        new_log_probs.data(),
        old_log_probs.data(),
        ref_ptr,
        advantages.data(),
        new_log_probs.size(),
        clip_low,
        clip_high,
        kl_beta,
        static_cast<uint32_t>(kl_kind),
        &res.summary,
        res.log_prob_grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<ScalarGradResult> sft_masked_ce_loss(
    std::span<const float> token_log_probs,
    std::span<const uint8_t> loss_mask
) {
    if (token_log_probs.size() != loss_mask.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "sft_masked_ce_loss length mismatch");
    }
    ScalarGradResult res{};
    res.grads.resize(token_log_probs.size(), 0.0f);
    const SynopStatus st = synop_rl_sft_masked_ce_loss(
        token_log_probs.data(),
        loss_mask.data(),
        token_log_probs.size(),
        &res.loss,
        res.grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<PreferenceLossResult> dpo_loss(
    std::span<const float> policy_chosen_logp,
    std::span<const float> policy_rejected_logp,
    std::span<const float> ref_chosen_logp = {},
    std::span<const float> ref_rejected_logp = {},
    double beta = 0.1,
    DpoKind kind = DpoKind::Sigmoid,
    double label_smoothing = 0.0,
    double simpo_gamma = 0.5
) {
    if (policy_chosen_logp.size() != policy_rejected_logp.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dpo_loss length mismatch");
    }
    const float* rc_ptr = nullptr;
    const float* rr_ptr = nullptr;
    if (!ref_chosen_logp.empty() || !ref_rejected_logp.empty()) {
        if (ref_chosen_logp.size() != policy_chosen_logp.size() ||
            ref_rejected_logp.size() != policy_chosen_logp.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dpo_loss ref length mismatch");
        }
        rc_ptr = ref_chosen_logp.data();
        rr_ptr = ref_rejected_logp.data();
    }
    PreferenceLossResult res{};
    res.chosen_grads.resize(policy_chosen_logp.size(), 0.0f);
    res.rejected_grads.resize(policy_chosen_logp.size(), 0.0f);
    const SynopStatus st = synop_rl_dpo_loss(
        policy_chosen_logp.data(),
        policy_rejected_logp.data(),
        rc_ptr,
        rr_ptr,
        policy_chosen_logp.size(),
        beta,
        static_cast<uint32_t>(kind),
        label_smoothing,
        simpo_gamma,
        &res.summary,
        res.chosen_grads.data(),
        res.rejected_grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<ScalarGradResult> kto_loss(
    std::span<const float> policy_logp,
    std::span<const float> ref_logp,
    std::span<const uint8_t> desirable,
    double beta = 0.1,
    double desirable_weight = 1.0,
    double undesirable_weight = 1.0
) {
    if (policy_logp.size() != ref_logp.size() || policy_logp.size() != desirable.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "kto_loss length mismatch");
    }
    ScalarGradResult res{};
    res.grads.resize(policy_logp.size(), 0.0f);
    const SynopStatus st = synop_rl_kto_loss(
        policy_logp.data(),
        ref_logp.data(),
        desirable.data(),
        policy_logp.size(),
        beta,
        desirable_weight,
        undesirable_weight,
        &res.loss,
        res.grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<PreferenceLossResult> orpo_loss(
    std::span<const float> chosen_avg_logp,
    std::span<const float> rejected_avg_logp,
    double lam = 0.1
) {
    if (chosen_avg_logp.size() != rejected_avg_logp.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "orpo_loss length mismatch");
    }
    PreferenceLossResult res{};
    res.chosen_grads.resize(chosen_avg_logp.size(), 0.0f);
    res.rejected_grads.resize(chosen_avg_logp.size(), 0.0f);
    const SynopStatus st = synop_rl_orpo_loss(
        chosen_avg_logp.data(),
        rejected_avg_logp.data(),
        chosen_avg_logp.size(),
        lam,
        &res.summary,
        res.chosen_grads.data(),
        res.rejected_grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<PreferenceLossResult> bradley_terry_reward_loss(
    std::span<const float> chosen_scores,
    std::span<const float> rejected_scores,
    double margin = 0.0
) {
    if (chosen_scores.size() != rejected_scores.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "bradley_terry_reward_loss length mismatch");
    }
    PreferenceLossResult res{};
    res.chosen_grads.resize(chosen_scores.size(), 0.0f);
    res.rejected_grads.resize(chosen_scores.size(), 0.0f);
    const SynopStatus st = synop_rl_bradley_terry_reward_loss(
        chosen_scores.data(),
        rejected_scores.data(),
        chosen_scores.size(),
        margin,
        &res.summary,
        res.chosen_grads.data(),
        res.rejected_grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

// ============================================================================
// 3. On-Policy Distillation (OPD / GKD)
// ============================================================================

[[nodiscard]] inline Expected<OpdLossResult> opd_divergence_loss_ex(
    std::span<const float> student_log_probs,
    std::span<const float> teacher_log_probs,
    OpdMode mode = OpdMode::ReverseKl,
    std::span<const float> weights = {},
    double beta = 0.5,
    double alpha = 0.1
) {
    if (student_log_probs.size() != teacher_log_probs.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "opd_divergence_loss_ex length mismatch");
    }
    const float* w_ptr = nullptr;
    if (!weights.empty()) {
        if (weights.size() != student_log_probs.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "opd weights length mismatch");
        }
        w_ptr = weights.data();
    }
    OpdLossResult res{};
    res.student_log_prob_grads.resize(student_log_probs.size(), 0.0f);
    const SynopStatus st = synop_rl_opd_divergence_loss_ex(
        student_log_probs.data(),
        teacher_log_probs.data(),
        w_ptr,
        student_log_probs.size(),
        static_cast<uint32_t>(mode),
        beta,
        alpha,
        &res.summary,
        res.student_log_prob_grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<std::vector<float>> opd_hybrid_advantage(
    std::span<const float> student_log_probs,
    std::span<const float> teacher_log_probs,
    float rl_advantage,
    double rl_weight = 1.0,
    double opd_weight = 1.0
) {
    if (student_log_probs.size() != teacher_log_probs.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "opd_hybrid_advantage length mismatch");
    }
    std::vector<float> out(student_log_probs.size(), 0.0f);
    const SynopStatus st = synop_rl_opd_hybrid_advantage(
        student_log_probs.data(),
        teacher_log_probs.data(),
        student_log_probs.size(),
        rl_advantage,
        rl_weight,
        opd_weight,
        out.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

// ============================================================================
// 4. Distribution Matching Distillation (DMD / DMD2) & Consistency (sCM)
// ============================================================================

[[nodiscard]] inline Expected<ScalarGradResult> dmd_score_matching_grad(
    std::span<const float> x_fake,
    std::span<const float> real_score_pred,
    std::span<const float> fake_score_pred,
    double timestep_weight = 1.0,
    bool normalize = true
) {
    if (x_fake.size() != real_score_pred.size() || x_fake.size() != fake_score_pred.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dmd_score_matching_grad length mismatch");
    }
    ScalarGradResult res{};
    res.grads.resize(x_fake.size(), 0.0f);
    const SynopStatus st = synop_rl_dmd_score_matching_grad(
        x_fake.data(),
        real_score_pred.data(),
        fake_score_pred.data(),
        x_fake.size(),
        timestep_weight,
        normalize,
        &res.loss,
        res.grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<double> fake_score_denoising_loss(
    std::span<const float> fake_score_pred,
    std::span<const float> target,
    double weight = 1.0
) noexcept {
    if (fake_score_pred.size() != target.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "fake_score_denoising_loss length mismatch");
    }
    double loss = 0.0;
    const SynopStatus st = synop_rl_fake_score_denoising_loss(
        fake_score_pred.data(), target.data(), fake_score_pred.size(), weight, &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<double> dmd2_gan_critic_loss(
    std::span<const float> real_logits,
    std::span<const float> fake_logits
) noexcept {
    if (real_logits.size() != fake_logits.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dmd2_gan_critic_loss length mismatch");
    }
    double loss = 0.0;
    const SynopStatus st = synop_rl_dmd2_gan_critic_loss(
        real_logits.data(), fake_logits.data(), real_logits.size(), &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<double> dmd2_gan_generator_loss(
    std::span<const float> fake_logits
) noexcept {
    double loss = 0.0;
    const SynopStatus st =
        synop_rl_dmd2_gan_generator_loss(fake_logits.data(), fake_logits.size(), &loss);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<ScalarGradResult> dmd_regression_anchor_loss(
    std::span<const float> x_fake,
    std::span<const float> x_anchor,
    double weight = 1.0
) {
    if (x_fake.size() != x_anchor.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dmd_regression_anchor_loss length mismatch");
    }
    ScalarGradResult res{};
    res.grads.resize(x_fake.size(), 0.0f);
    const SynopStatus st = synop_rl_dmd_regression_anchor_loss(
        x_fake.data(), x_anchor.data(), x_fake.size(), weight, &res.loss, res.grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<ScalarGradResult> scm_consistency_loss(
    std::span<const float> pred_t,
    std::span<const float> target_t_minus_dt,
    double huber_c = 0.05,
    double weight = 1.0
) {
    if (pred_t.size() != target_t_minus_dt.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "scm_consistency_loss length mismatch");
    }
    ScalarGradResult res{};
    res.grads.resize(pred_t.size(), 0.0f);
    const SynopStatus st = synop_rl_scm_consistency_loss(
        pred_t.data(),
        target_t_minus_dt.data(),
        pred_t.size(),
        huber_c,
        weight,
        &res.loss,
        res.grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

// ============================================================================
// 5. Image / Video Diffusion & Flow RL + Audio LM RL
// ============================================================================

[[nodiscard]] inline Expected<PolicyLossResult> ddpo_flow_grpo_loss(
    std::span<const float> new_step_log_probs,
    std::span<const float> old_step_log_probs,
    float advantage,
    std::span<const float> ref_step_log_probs = {},
    std::span<const float> step_weights = {},
    double clip_low = 0.2,
    double clip_high = 0.2,
    double kl_beta = 0.04,
    KlKind kl_kind = KlKind::K3
) {
    if (new_step_log_probs.size() != old_step_log_probs.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ddpo_flow_grpo_loss length mismatch");
    }
    const float* ref_ptr = nullptr;
    if (!ref_step_log_probs.empty()) {
        if (ref_step_log_probs.size() != new_step_log_probs.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ref_step_log_probs length mismatch");
        }
        ref_ptr = ref_step_log_probs.data();
    }
    const float* sw_ptr = nullptr;
    if (!step_weights.empty()) {
        if (step_weights.size() != new_step_log_probs.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "step_weights length mismatch");
        }
        sw_ptr = step_weights.data();
    }
    PolicyLossResult res{};
    res.log_prob_grads.resize(new_step_log_probs.size(), 0.0f);
    const SynopStatus st = synop_rl_ddpo_flow_grpo_loss(
        new_step_log_probs.data(),
        old_step_log_probs.data(),
        ref_ptr,
        sw_ptr,
        new_step_log_probs.size(),
        advantage,
        clip_low,
        clip_high,
        kl_beta,
        static_cast<uint32_t>(kl_kind),
        &res.summary,
        res.log_prob_grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<DiffusionDpoResult> diffusion_dpo_loss(
    std::span<const float> model_pred_w,
    std::span<const float> target_w,
    std::span<const float> ref_pred_w,
    std::span<const float> model_pred_l,
    std::span<const float> target_l,
    std::span<const float> ref_pred_l,
    double beta = 1000.0
) {
    const size_t n = model_pred_w.size();
    if (target_w.size() != n || ref_pred_w.size() != n || model_pred_l.size() != n ||
        target_l.size() != n || ref_pred_l.size() != n) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "diffusion_dpo_loss length mismatch");
    }
    DiffusionDpoResult res{};
    res.winner_grads.resize(n, 0.0f);
    res.loser_grads.resize(n, 0.0f);
    const SynopStatus st = synop_rl_diffusion_dpo_loss(
        model_pred_w.data(),
        target_w.data(),
        ref_pred_w.data(),
        model_pred_l.data(),
        target_l.data(),
        ref_pred_l.data(),
        n,
        beta,
        &res.summary,
        res.winner_grads.data(),
        res.loser_grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<ScalarGradResult> refl_direct_reward_loss(
    float reward_score,
    double reward_scale,
    std::span<const float> model_pred,
    std::span<const float> anchor_pred = {},
    double anchor_weight = 0.0
) {
    const float* ap_ptr = nullptr;
    if (!anchor_pred.empty()) {
        if (anchor_pred.size() != model_pred.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "anchor_pred length mismatch");
        }
        ap_ptr = anchor_pred.data();
    }
    ScalarGradResult res{};
    res.grads.resize(model_pred.size(), 0.0f);
    const SynopStatus st = synop_rl_refl_direct_reward_loss(
        reward_score,
        reward_scale,
        model_pred.data(),
        ap_ptr,
        model_pred.size(),
        anchor_weight,
        &res.loss,
        res.grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<double> video_temporal_consistency_loss(
    std::span<const float> flat_frame_latents,
    size_t num_frames,
    size_t frame_dim,
    double first_order_weight = 0.1,
    double flicker_weight = 0.2
) noexcept {
    if (num_frames * frame_dim != flat_frame_latents.size()) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG, "video_temporal_consistency_loss shape mismatch"
        );
    }
    double loss = 0.0;
    const SynopStatus st = synop_rl_video_temporal_consistency_loss(
        flat_frame_latents.data(),
        num_frames,
        frame_dim,
        first_order_weight,
        flicker_weight,
        &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<PolicyLossResult> rvq_multi_codebook_grpo_loss(
    std::span<const float> new_text_lp,
    std::span<const float> old_text_lp,
    std::span<const std::vector<float>> new_cb_lps,
    std::span<const std::vector<float>> old_cb_lps,
    double text_weight,
    std::span<const double> codebook_weights,
    float advantage,
    std::span<const float> ref_text_lp = {},
    std::span<const std::vector<float>> ref_cb_lps = {},
    double clip_low = 0.2,
    double clip_high = 0.2,
    double kl_beta = 0.04,
    KlKind kl_kind = KlKind::K3
) {
    if (new_text_lp.size() != old_text_lp.size() ||
        new_cb_lps.size() != old_cb_lps.size() ||
        new_cb_lps.size() != codebook_weights.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "rvq_multi_codebook_grpo_loss shape mismatch");
    }
    const bool has_ref_cb = !ref_cb_lps.empty();
    if (has_ref_cb && ref_cb_lps.size() != new_cb_lps.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ref_cb_lps count mismatch");
    }
    std::vector<size_t> cb_lens;
    std::vector<float> ncb_flat;
    std::vector<float> ocb_flat;
    std::vector<float> rcb_flat;
    cb_lens.reserve(new_cb_lps.size());
    for (size_t q = 0; q < new_cb_lps.size(); ++q) {
        if (new_cb_lps[q].size() != old_cb_lps[q].size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "codebook length mismatch");
        }
        if (has_ref_cb && ref_cb_lps[q].size() != new_cb_lps[q].size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ref codebook length mismatch");
        }
        cb_lens.push_back(new_cb_lps[q].size());
        ncb_flat.insert(ncb_flat.end(), new_cb_lps[q].begin(), new_cb_lps[q].end());
        ocb_flat.insert(ocb_flat.end(), old_cb_lps[q].begin(), old_cb_lps[q].end());
        if (has_ref_cb) {
            rcb_flat.insert(rcb_flat.end(), ref_cb_lps[q].begin(), ref_cb_lps[q].end());
        }
    }
    const size_t total_grads = new_text_lp.size() + ncb_flat.size();
    PolicyLossResult res{};
    res.log_prob_grads.resize(total_grads, 0.0f);
    size_t out_len = 0;
    const SynopStatus st = synop_rl_rvq_multi_codebook_grpo_loss(
        new_text_lp.data(),
        old_text_lp.data(),
        ref_text_lp.empty() ? nullptr : ref_text_lp.data(),
        new_text_lp.size(),
        ncb_flat.data(),
        ocb_flat.data(),
        has_ref_cb ? rcb_flat.data() : nullptr,
        cb_lens.data(),
        cb_lens.size(),
        text_weight,
        codebook_weights.data(),
        advantage,
        clip_low,
        clip_high,
        kl_beta,
        static_cast<uint32_t>(kl_kind),
        &res.summary,
        res.log_prob_grads.data(),
        res.log_prob_grads.size(),
        &out_len
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    res.log_prob_grads.resize(out_len);
    return res;
}

[[nodiscard]] inline Expected<double> audio_text_alignment_loss(
    std::span<const SynopRlAlignmentSpan> spans,
    double min_frames_per_tok = 1.0,
    double max_frames_per_tok = 10.0
) noexcept {
    double loss = 0.0;
    const SynopStatus st = synop_rl_audio_text_alignment_loss(
        spans.data(), spans.size(), min_frames_per_tok, max_frames_per_tok, &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

// ============================================================================
// 6. Classic Control / Offline / World Model (DreamerV3) RL
// ============================================================================

[[nodiscard]] inline Expected<ScalarGradResult> sac_critic_loss(
    std::span<const float> q_pred,
    std::span<const float> q_target,
    std::span<const float> is_weights = {}
) {
    if (q_pred.size() != q_target.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "sac_critic_loss length mismatch");
    }
    const float* iw_ptr = nullptr;
    if (!is_weights.empty()) {
        if (is_weights.size() != q_pred.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "is_weights length mismatch");
        }
        iw_ptr = is_weights.data();
    }
    ScalarGradResult res{};
    res.grads.resize(q_pred.size(), 0.0f);
    const SynopStatus st = synop_rl_sac_critic_loss(
        q_pred.data(), q_target.data(), iw_ptr, q_pred.size(), &res.loss, res.grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<double> sac_actor_loss(
    std::span<const float> log_probs,
    std::span<const float> min_q_values,
    double alpha
) noexcept {
    if (log_probs.size() != min_q_values.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "sac_actor_loss length mismatch");
    }
    double loss = 0.0;
    const SynopStatus st = synop_rl_sac_actor_loss(
        log_probs.data(), min_q_values.data(), log_probs.size(), alpha, &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<SynopRlSacAlphaSummary> sac_alpha_loss(
    double log_alpha,
    std::span<const float> log_probs,
    double target_entropy
) noexcept {
    SynopRlSacAlphaSummary out{};
    const SynopStatus st = synop_rl_sac_alpha_loss(
        log_alpha, log_probs.data(), log_probs.size(), target_entropy, &out
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> td3_actor_loss(
    std::span<const float> q1_values
) noexcept {
    double loss = 0.0;
    const SynopStatus st = synop_rl_td3_actor_loss(q1_values.data(), q1_values.size(), &loss);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<ScalarGradResult> double_dqn_huber_loss(
    std::span<const float> q_taken,
    std::span<const float> targets,
    double delta = 1.0,
    std::span<const float> is_weights = {}
) {
    if (q_taken.size() != targets.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "double_dqn_huber_loss length mismatch");
    }
    const float* iw_ptr = nullptr;
    if (!is_weights.empty()) {
        if (is_weights.size() != q_taken.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "is_weights length mismatch");
        }
        iw_ptr = is_weights.data();
    }
    ScalarGradResult res{};
    res.grads.resize(q_taken.size(), 0.0f);
    const SynopStatus st = synop_rl_double_dqn_huber_loss(
        q_taken.data(),
        targets.data(),
        iw_ptr,
        q_taken.size(),
        delta,
        &res.loss,
        res.grads.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<double> cql_conservative_penalty(
    std::span<const float> flat_q_all_actions,
    size_t num_samples,
    size_t num_actions,
    std::span<const float> q_dataset,
    double cql_alpha = 1.0
) noexcept {
    if (num_samples * num_actions != flat_q_all_actions.size() ||
        q_dataset.size() != num_samples) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "cql_conservative_penalty shape mismatch");
    }
    double loss = 0.0;
    const SynopStatus st = synop_rl_cql_conservative_penalty(
        flat_q_all_actions.data(),
        num_samples,
        num_actions,
        q_dataset.data(),
        cql_alpha,
        &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<double> iql_expectile_loss(
    std::span<const float> q_values,
    std::span<const float> v_values,
    double tau = 0.7
) noexcept {
    if (q_values.size() != v_values.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "iql_expectile_loss length mismatch");
    }
    double loss = 0.0;
    const SynopStatus st = synop_rl_iql_expectile_loss(
        q_values.data(), v_values.data(), q_values.size(), tau, &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline Expected<std::vector<float>> dreamer_lambda_returns(
    std::span<const float> rewards,
    std::span<const float> values,
    std::span<const float> continues,
    double gamma = 0.99,
    double gae_lambda = 0.95
) {
    if (rewards.size() != values.size() || rewards.size() != continues.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "dreamer_lambda_returns length mismatch");
    }
    std::vector<float> out(rewards.size(), 0.0f);
    const SynopStatus st = synop_rl_dreamer_lambda_returns(
        rewards.data(),
        values.data(),
        continues.data(),
        rewards.size(),
        gamma,
        gae_lambda,
        out.data()
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> world_dynamics_kl_loss(
    std::span<const float> post_log_probs,
    std::span<const float> prior_log_probs,
    double free_bits = 1.0
) noexcept {
    if (post_log_probs.size() != prior_log_probs.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "world_dynamics_kl_loss length mismatch");
    }
    double loss = 0.0;
    const SynopStatus st = synop_rl_world_dynamics_kl_loss(
        post_log_probs.data(), prior_log_probs.data(), post_log_probs.size(), free_bits, &loss
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return loss;
}

[[nodiscard]] inline double symlog(double x) noexcept { return synop_rl_symlog(x); }
[[nodiscard]] inline double symexp(double x) noexcept { return synop_rl_symexp(x); }

// ============================================================================
// 7. Opaque 8B Move-Only RAII Replay Buffers & Sampled Batches
// ============================================================================

class ReplayBatch {
public:
    ReplayBatch() noexcept : handle_(nullptr) {}
    explicit ReplayBatch(SynopReplayBatchHandle* raw) noexcept : handle_(raw) {}

    ReplayBatch(ReplayBatch&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    ReplayBatch& operator=(ReplayBatch&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ReplayBatch(const ReplayBatch&) = delete;
    ReplayBatch& operator=(const ReplayBatch&) = delete;

    ~ReplayBatch() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_replay_batch_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopReplayBatchHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopReplayBatchHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_rl_replay_batch_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<SynopRlReplayTransitionInfo> item_info(size_t index) const noexcept {
        SynopRlReplayTransitionInfo info{};
        const SynopStatus st = synop_rl_replay_batch_item_info(handle_, index, &info);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return info;
    }

    [[nodiscard]] Expected<std::vector<float>> obs_at(size_t index) const {
        auto info = item_info(index);
        if (!info) {
            return info.error();
        }
        std::vector<float> out(info.value().obs_len, 0.0f);
        if (!out.empty()) {
            const SynopStatus st =
                synop_rl_replay_batch_copy_obs(handle_, index, out.data(), out.size());
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
        }
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> action_at(size_t index) const {
        auto info = item_info(index);
        if (!info) {
            return info.error();
        }
        std::vector<float> out(info.value().action_len, 0.0f);
        if (!out.empty()) {
            const SynopStatus st =
                synop_rl_replay_batch_copy_action(handle_, index, out.data(), out.size());
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
        }
        return out;
    }

    [[nodiscard]] Expected<std::vector<float>> next_obs_at(size_t index) const {
        auto info = item_info(index);
        if (!info) {
            return info.error();
        }
        std::vector<float> out(info.value().next_obs_len, 0.0f);
        if (!out.empty()) {
            const SynopStatus st =
                synop_rl_replay_batch_copy_next_obs(handle_, index, out.data(), out.size());
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
        }
        return out;
    }

private:
    SynopReplayBatchHandle* handle_;
};

static_assert(
    sizeof(ReplayBatch) == sizeof(void*),
    "synop::rl::ReplayBatch must be an 8-byte zero-overhead RAII handle"
);

class UniformReplayBuffer {
public:
    UniformReplayBuffer() noexcept : handle_(nullptr) {}
    explicit UniformReplayBuffer(SynopUniformReplayBufferHandle* raw) noexcept : handle_(raw) {}

    UniformReplayBuffer(UniformReplayBuffer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    UniformReplayBuffer& operator=(UniformReplayBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    UniformReplayBuffer(const UniformReplayBuffer&) = delete;
    UniformReplayBuffer& operator=(const UniformReplayBuffer&) = delete;

    ~UniformReplayBuffer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_uniform_replay_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopUniformReplayBufferHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopUniformReplayBufferHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<UniformReplayBuffer> create(
        size_t capacity,
        uint64_t seed = 42
    ) noexcept {
        SynopUniformReplayBufferHandle* raw = nullptr;
        const SynopStatus st = synop_rl_uniform_replay_new(capacity, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return UniformReplayBuffer(raw);
    }

    [[nodiscard]] Expected<size_t> capacity() const noexcept {
        size_t c = 0;
        const SynopStatus st = synop_rl_uniform_replay_capacity(handle_, &c);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return c;
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_rl_uniform_replay_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<void> push(
        std::span<const float> obs,
        std::span<const float> action,
        float reward,
        std::span<const float> next_obs,
        bool terminated = false,
        bool truncated = false,
        float log_prob = 0.0f,
        float value = 0.0f
    ) noexcept {
        const SynopStatus st = synop_rl_uniform_replay_push(
            handle_,
            obs.data(),
            obs.size(),
            action.data(),
            action.size(),
            reward,
            next_obs.data(),
            next_obs.size(),
            terminated,
            truncated,
            log_prob,
            value
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<ReplayBatch> sample(size_t batch_size) noexcept {
        SynopReplayBatchHandle* raw = nullptr;
        const SynopStatus st = synop_rl_uniform_replay_sample(handle_, batch_size, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ReplayBatch(raw);
    }

private:
    SynopUniformReplayBufferHandle* handle_;
};

static_assert(
    sizeof(UniformReplayBuffer) == sizeof(void*),
    "synop::rl::UniformReplayBuffer must be an 8-byte zero-overhead RAII handle"
);

class PrioritizedReplayBuffer {
public:
    PrioritizedReplayBuffer() noexcept : handle_(nullptr) {}
    explicit PrioritizedReplayBuffer(SynopPrioritizedReplayBufferHandle* raw) noexcept
        : handle_(raw) {}

    PrioritizedReplayBuffer(PrioritizedReplayBuffer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    PrioritizedReplayBuffer& operator=(PrioritizedReplayBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    PrioritizedReplayBuffer(const PrioritizedReplayBuffer&) = delete;
    PrioritizedReplayBuffer& operator=(const PrioritizedReplayBuffer&) = delete;

    ~PrioritizedReplayBuffer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_prioritized_replay_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopPrioritizedReplayBufferHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopPrioritizedReplayBufferHandle* raw_handle() const noexcept {
        return handle_;
    }

    [[nodiscard]] static Expected<PrioritizedReplayBuffer> create(
        size_t capacity,
        double alpha = 0.6,
        double beta = 0.4,
        uint64_t seed = 42
    ) noexcept {
        SynopPrioritizedReplayBufferHandle* raw = nullptr;
        const SynopStatus st =
            synop_rl_prioritized_replay_new(capacity, alpha, beta, seed, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PrioritizedReplayBuffer(raw);
    }

    [[nodiscard]] Expected<size_t> capacity() const noexcept {
        size_t c = 0;
        const SynopStatus st = synop_rl_prioritized_replay_capacity(handle_, &c);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return c;
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_rl_prioritized_replay_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<void> set_beta(double beta) noexcept {
        const SynopStatus st = synop_rl_prioritized_replay_set_beta(handle_, beta);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<void> push(
        std::span<const float> obs,
        std::span<const float> action,
        float reward,
        std::span<const float> next_obs,
        bool terminated = false,
        bool truncated = false,
        float log_prob = 0.0f,
        float value = 0.0f
    ) noexcept {
        const SynopStatus st = synop_rl_prioritized_replay_push(
            handle_,
            obs.data(),
            obs.size(),
            action.data(),
            action.size(),
            reward,
            next_obs.data(),
            next_obs.size(),
            terminated,
            truncated,
            log_prob,
            value
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<ReplayBatch> sample(size_t batch_size) noexcept {
        SynopReplayBatchHandle* raw = nullptr;
        const SynopStatus st = synop_rl_prioritized_replay_sample(handle_, batch_size, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return ReplayBatch(raw);
    }

    [[nodiscard]] Expected<void> update_priorities(
        std::span<const uint64_t> indices,
        std::span<const float> td_errors
    ) noexcept {
        if (indices.size() != td_errors.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "update_priorities length mismatch");
        }
        const SynopStatus st = synop_rl_prioritized_replay_update_priorities(
            handle_, indices.data(), td_errors.data(), indices.size()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

private:
    SynopPrioritizedReplayBufferHandle* handle_;
};

static_assert(
    sizeof(PrioritizedReplayBuffer) == sizeof(void*),
    "synop::rl::PrioritizedReplayBuffer must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 8. Full 141-Symbol RL Catalog
// ============================================================================

[[nodiscard]] inline Expected<SynopRlCatalog> catalog() noexcept {
    SynopRlCatalog out{};
    const SynopStatus st = synop_rl_catalog(&out);
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

// ============================================================================
// 9. Live Estimators, Adapters & Callback Value Types
// ============================================================================

enum class GrpoAdvantageKind : uint32_t {
    StandardGrpo = SYNOP_RL_GRPO_ADV_STANDARD,
    DrGrpo = SYNOP_RL_GRPO_ADV_DR_GRPO,
    Rloo = SYNOP_RL_GRPO_ADV_RLOO,
};

enum class PreferenceAlgorithm : uint32_t {
    DpoSigmoid = SYNOP_RL_PREF_ALGO_DPO_SIGMOID,
    DpoIpo = SYNOP_RL_PREF_ALGO_DPO_IPO,
    DpoCdpo = SYNOP_RL_PREF_ALGO_DPO_CDPO,
    DpoSimPo = SYNOP_RL_PREF_ALGO_DPO_SIMPO,
    Orpo = SYNOP_RL_PREF_ALGO_ORPO,
    Kto = SYNOP_RL_PREF_ALGO_KTO,
};

/// Zero-copy view of a `TokenRollout` passed to C++20 reward/policy/ref/teacher callbacks.
struct SampleView {
    uint64_t sample_id{0};
    uint64_t group_id{0};
    std::span<const uint32_t> prompt_ids;
    std::span<const uint32_t> response_ids;
    std::span<const float> old_log_probs;
};

/// Zero-copy view passed to C++20 `PolicyBackend::apply_step` callbacks.
struct ApplyStepInput {
    std::span<const float> grads_flat;
    std::span<const size_t> sample_grad_lens;
    double learning_rate{0.0};
    std::optional<double> max_grad_norm;
};

/// Result returned by a C++20 `PolicyBackend::apply_step` callback.
struct ApplyStepResult {
    double grad_norm{0.0};
    std::optional<uint64_t> weight_generation;
};

/// Output returned by a C++20 `RolloutBackend` callback for one `(prompt, group_member)` rollout.
struct RolloutSampleOutput {
    std::vector<uint32_t> response_ids;
    std::vector<float> old_log_probs;
    std::vector<float> ref_log_probs;
    std::vector<float> values;
};

/// Value struct for scoring token rollouts via `CompositeReward::score`.
struct TokenRolloutSample {
    uint64_t sample_id{0};
    uint64_t group_id{0};
    std::vector<uint32_t> prompt_ids;
    std::vector<uint32_t> response_ids;
    std::vector<float> old_log_probs;
};

/// Prompt passed to `GrpoTrainer`, `PpoTrainer`, or `OpdTrainer`.
struct RolloutPrompt {
    uint64_t prompt_id{0};
    std::vector<uint32_t> token_ids;
};

/// Pairwise preference sample `(chosen > rejected)` for `DpoTrainer` and `RewardTrainer`.
struct PreferencePairInput {
    uint64_t prompt_id{0};
    std::vector<uint32_t> prompt_ids;
    std::vector<uint32_t> chosen_ids;
    std::vector<uint32_t> rejected_ids;
    std::vector<float> chosen_ref_log_probs;
    std::vector<float> rejected_ref_log_probs;
};

/// Unpaired binary-feedback sample for `DpoTrainer::kto_step`.
struct KtoSampleInput {
    uint64_t prompt_id{0};
    std::vector<uint32_t> prompt_ids;
    std::vector<uint32_t> response_ids;
    std::vector<float> ref_log_probs;
    bool desirable{true};
};

/// Supervised fine-tuning sample for `SftTrainer::step`.
struct SftSampleInput {
    std::vector<uint32_t> input_ids;
    std::vector<uint32_t> target_ids;
    std::vector<uint8_t> loss_mask;
};

/// Single-env step return value for C++20 `SyncVecEnv` step callbacks.
struct EnvStepOutput {
    float reward{0.0f};
    bool terminated{false};
    bool truncated{false};
};

/// Vectorized step result returned by `SyncVecEnv::step_all`.
struct VecEnvStepResult {
    std::vector<float> obs_flat;
    std::vector<SynopRlEnvStepInfo> steps;
};

[[nodiscard]] inline SynopRlGrpoConfig default_grpo_config() noexcept {
    SynopRlGrpoConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.clip_low = 0.2;
    cfg.clip_high = 0.2;
    cfg.kl_beta = 0.04;
    cfg.group_size = 4;
    cfg.ppo_epochs = 1;
    cfg.kl_kind = SYNOP_RL_KL_K3;
    cfg.advantage_kind = SYNOP_RL_GRPO_ADV_STANDARD;
    cfg.max_response_len = 256;
    cfg.weight_sync_every = 1;
    cfg.use_cached_ref = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlPpoConfig default_ppo_config() noexcept {
    SynopRlPpoConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.gamma = 1.0;
    cfg.gae_lambda = 0.95;
    cfg.clip_range = 0.2;
    cfg.vf_coef = 0.5;
    cfg.entropy_coef = 0.01;
    cfg.kl_coef = 0.05;
    cfg.ppo_epochs = 2;
    cfg.kl_kind = SYNOP_RL_KL_K3;
    cfg.max_response_len = 256;
    cfg.weight_sync_every = 1;
    cfg.use_cached_ref = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlDpoConfig default_dpo_config() noexcept {
    SynopRlDpoConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.beta = 0.1;
    cfg.label_smoothing = 0.0;
    cfg.simpo_gamma = 0.5;
    cfg.orpo_lambda = 0.1;
    cfg.kto_desirable_w = 1.0;
    cfg.kto_undesirable_w = 1.0;
    cfg.algorithm = SYNOP_RL_PREF_ALGO_DPO_SIGMOID;
    cfg.length_normalize = 0;
    cfg.use_cached_ref = 0;
    return cfg;
}

[[nodiscard]] inline SynopRlSftConfig default_sft_config() noexcept {
    SynopRlSftConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.completion_only = 1;
    return cfg;
}

[[nodiscard]] inline SynopRlOpdConfig default_opd_config() noexcept {
    SynopRlOpdConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.distill_weight = 1.0;
    cfg.rl_weight = 0.0;
    cfg.clip_range = 0.2;
    cfg.jsd_beta = 0.5;
    cfg.skew_alpha = 0.1;
    cfg.group_size = 2;
    cfg.opd_kind = SYNOP_RL_OPD_REVERSE_KL;
    cfg.max_response_len = 256;
    cfg.weight_sync_every = 1;
    return cfg;
}

[[nodiscard]] inline SynopRlRewardConfig default_reward_config() noexcept {
    SynopRlRewardConfig cfg{};
    cfg.learning_rate = 1e-4;
    cfg.max_grad_norm = 1.0;
    cfg.margin = 0.0;
    return cfg;
}

namespace detail {

template <typename Fn>
inline SynopStatus invoke_sample_vec_fn(
    Fn& fn,
    uint64_t sample_id,
    uint64_t group_id,
    const uint32_t* prompt_ids,
    size_t prompt_len,
    const uint32_t* response_ids,
    size_t response_len,
    const float* old_lps,
    size_t old_lps_len,
    float* out_values,
    size_t out_len
) noexcept {
    const SampleView view{
        sample_id,
        group_id,
        std::span<const uint32_t>(prompt_ids, prompt_len),
        std::span<const uint32_t>(response_ids, response_len),
        std::span<const float>(old_lps, old_lps_len),
    };
    const Expected<void> res = fn(view, std::span<float>(out_values, out_len));
    if (!res) {
        return res.error().code;
    }
    return SYNOP_OK;
}

template <typename Fn>
inline SynopStatus invoke_reward_fn(
    Fn& fn,
    uint64_t sample_id,
    uint64_t group_id,
    const uint32_t* prompt_ids,
    size_t prompt_len,
    const uint32_t* response_ids,
    size_t response_len,
    const float* old_lps,
    size_t old_lps_len,
    float* out_score
) noexcept {
    const SampleView view{
        sample_id,
        group_id,
        std::span<const uint32_t>(prompt_ids, prompt_len),
        std::span<const uint32_t>(response_ids, response_len),
        std::span<const float>(old_lps, old_lps_len),
    };
    const Expected<float> res = fn(view);
    if (!res) {
        return res.error().code;
    }
    *out_score = res.value();
    return SYNOP_OK;
}

template <typename Fn>
inline SynopStatus invoke_apply_step_fn(
    Fn& fn,
    const float* grads_flat,
    const size_t* sample_grad_lens,
    size_t num_samples,
    double learning_rate,
    bool has_max_grad_norm,
    double max_grad_norm,
    double* out_grad_norm,
    uint64_t* inout_weight_generation
) noexcept {
    size_t total = 0;
    for (size_t i = 0; i < num_samples; ++i) {
        total += sample_grad_lens[i];
    }
    const ApplyStepInput input{
        std::span<const float>(grads_flat, total),
        std::span<const size_t>(sample_grad_lens, num_samples),
        learning_rate,
        has_max_grad_norm ? std::optional<double>(max_grad_norm) : std::nullopt,
    };
    const Expected<ApplyStepResult> res = fn(input);
    if (!res) {
        return res.error().code;
    }
    *out_grad_norm = res.value().grad_norm;
    if (res.value().weight_generation.has_value()) {
        *inout_weight_generation = res.value().weight_generation.value();
    }
    return SYNOP_OK;
}

template <typename Fn>
inline SynopStatus invoke_rollout_fn(
    Fn& fn,
    uint64_t prompt_id,
    const uint32_t* prompt_ids,
    size_t prompt_len,
    size_t group_member_idx,
    uint32_t* out_response_ids,
    float* out_old_log_probs,
    float* out_ref_log_probs,
    float* out_values,
    size_t max_response_len,
    size_t* out_response_len,
    bool* out_has_ref,
    bool* out_has_values
) noexcept {
    const Expected<RolloutSampleOutput> res =
        fn(prompt_id, std::span<const uint32_t>(prompt_ids, prompt_len), group_member_idx);
    if (!res) {
        return res.error().code;
    }
    const RolloutSampleOutput& out = res.value();
    const size_t n = out.response_ids.size();
    if (n == 0 || n > max_response_len || out.old_log_probs.size() != n) {
        return SYNOP_ERR_INVALID_ARG;
    }
    std::memcpy(out_response_ids, out.response_ids.data(), n * sizeof(uint32_t));
    std::memcpy(out_old_log_probs, out.old_log_probs.data(), n * sizeof(float));
    *out_response_len = n;
    if (!out.ref_log_probs.empty()) {
        if (out.ref_log_probs.size() != n) {
            return SYNOP_ERR_INVALID_ARG;
        }
        std::memcpy(out_ref_log_probs, out.ref_log_probs.data(), n * sizeof(float));
        *out_has_ref = true;
    } else {
        *out_has_ref = false;
    }
    if (!out.values.empty()) {
        if (out.values.size() != n) {
            return SYNOP_ERR_INVALID_ARG;
        }
        std::memcpy(out_values, out.values.data(), n * sizeof(float));
        *out_has_values = true;
    } else {
        *out_has_values = false;
    }
    return SYNOP_OK;
}

struct FlattenedPrompts {
    std::vector<uint64_t> ids;
    std::vector<uint32_t> tokens_flat;
    std::vector<size_t> lens;
};

inline FlattenedPrompts flatten_prompts(std::span<const RolloutPrompt> prompts) {
    FlattenedPrompts out{};
    out.ids.reserve(prompts.size());
    out.lens.reserve(prompts.size());
    for (const auto& p : prompts) {
        out.ids.push_back(p.prompt_id);
        out.lens.push_back(p.token_ids.size());
        out.tokens_flat.insert(out.tokens_flat.end(), p.token_ids.begin(), p.token_ids.end());
    }
    return out;
}

template <typename T>
inline void destroy_heap_bundle(void* ud) noexcept {
    delete static_cast<T*>(ud);
}

} // namespace detail

/// 8-byte move-only RAII wrapper around `SynopGrpoNormalizerHandle`.
class GrpoGroupNormalizer {
public:
    GrpoGroupNormalizer() noexcept : handle_(nullptr) {}
    explicit GrpoGroupNormalizer(SynopGrpoNormalizerHandle* raw) noexcept : handle_(raw) {}

    GrpoGroupNormalizer(GrpoGroupNormalizer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GrpoGroupNormalizer& operator=(GrpoGroupNormalizer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GrpoGroupNormalizer(const GrpoGroupNormalizer&) = delete;
    GrpoGroupNormalizer& operator=(const GrpoGroupNormalizer&) = delete;

    ~GrpoGroupNormalizer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_grpo_normalizer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGrpoNormalizerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGrpoNormalizerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GrpoGroupNormalizer> create(
        bool scale_by_std = true,
        double eps = 1e-6
    ) noexcept {
        SynopGrpoNormalizerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_grpo_normalizer_new(scale_by_std, eps, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GrpoGroupNormalizer(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> compute(
        std::span<const uint64_t> group_ids,
        std::span<const float> rewards
    ) const {
        if (group_ids.size() != rewards.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "GrpoGroupNormalizer length mismatch");
        }
        std::vector<float> out(rewards.size(), 0.0f);
        const SynopStatus st = synop_rl_grpo_normalizer_compute(
            handle_, group_ids.data(), rewards.data(), rewards.size(), out.data()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopGrpoNormalizerHandle* handle_;
};

static_assert(
    sizeof(GrpoGroupNormalizer) == sizeof(void*),
    "synop::rl::GrpoGroupNormalizer must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopRlooEstimatorHandle`.
class RlooEstimator {
public:
    RlooEstimator() noexcept : handle_(nullptr) {}
    explicit RlooEstimator(SynopRlooEstimatorHandle* raw) noexcept : handle_(raw) {}

    RlooEstimator(RlooEstimator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    RlooEstimator& operator=(RlooEstimator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    RlooEstimator(const RlooEstimator&) = delete;
    RlooEstimator& operator=(const RlooEstimator&) = delete;

    ~RlooEstimator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_rloo_estimator_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopRlooEstimatorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopRlooEstimatorHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<RlooEstimator> create() noexcept {
        SynopRlooEstimatorHandle* raw = nullptr;
        const SynopStatus st = synop_rl_rloo_estimator_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return RlooEstimator(raw);
    }

    [[nodiscard]] Expected<std::vector<float>> compute(
        std::span<const uint64_t> group_ids,
        std::span<const float> rewards
    ) const {
        if (group_ids.size() != rewards.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "RlooEstimator length mismatch");
        }
        std::vector<float> out(rewards.size(), 0.0f);
        const SynopStatus st = synop_rl_rloo_estimator_compute(
            handle_, group_ids.data(), rewards.data(), rewards.size(), out.data()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return out;
    }

private:
    SynopRlooEstimatorHandle* handle_;
};

static_assert(
    sizeof(RlooEstimator) == sizeof(void*),
    "synop::rl::RlooEstimator must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopGaeEstimatorHandle`.
class GaeEstimator {
public:
    GaeEstimator() noexcept : handle_(nullptr) {}
    explicit GaeEstimator(SynopGaeEstimatorHandle* raw) noexcept : handle_(raw) {}

    GaeEstimator(GaeEstimator&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    GaeEstimator& operator=(GaeEstimator&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GaeEstimator(const GaeEstimator&) = delete;
    GaeEstimator& operator=(const GaeEstimator&) = delete;

    ~GaeEstimator() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_gae_estimator_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGaeEstimatorHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGaeEstimatorHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GaeEstimator> create(
        double gamma = 0.99,
        double gae_lambda = 0.95,
        bool normalize = true
    ) noexcept {
        SynopGaeEstimatorHandle* raw = nullptr;
        const SynopStatus st = synop_rl_gae_estimator_new(gamma, gae_lambda, normalize, &raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GaeEstimator(raw);
    }

    [[nodiscard]] Expected<GaeResult> compute(
        std::span<const float> rewards,
        std::span<const float> values,
        std::span<const uint8_t> dones,
        float last_value = 0.0f
    ) const {
        if (rewards.size() != values.size() || rewards.size() != dones.size()) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "GaeEstimator length mismatch");
        }
        GaeResult res{};
        res.advantages.resize(rewards.size(), 0.0f);
        res.returns.resize(rewards.size(), 0.0f);
        const SynopStatus st = synop_rl_gae_estimator_compute(
            handle_,
            rewards.data(),
            values.data(),
            dones.data(),
            rewards.size(),
            last_value,
            res.advantages.data(),
            res.returns.data()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return res;
    }

private:
    SynopGaeEstimatorHandle* handle_;
};

static_assert(
    sizeof(GaeEstimator) == sizeof(void*),
    "synop::rl::GaeEstimator must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopNoOpWeightSyncHandle`.
class NoOpWeightSync {
public:
    NoOpWeightSync() noexcept : handle_(nullptr) {}
    explicit NoOpWeightSync(SynopNoOpWeightSyncHandle* raw) noexcept : handle_(raw) {}

    NoOpWeightSync(NoOpWeightSync&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    NoOpWeightSync& operator=(NoOpWeightSync&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    NoOpWeightSync(const NoOpWeightSync&) = delete;
    NoOpWeightSync& operator=(const NoOpWeightSync&) = delete;

    ~NoOpWeightSync() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_noop_weight_sync_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopNoOpWeightSyncHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopNoOpWeightSyncHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<NoOpWeightSync> create() noexcept {
        SynopNoOpWeightSyncHandle* raw = nullptr;
        const SynopStatus st = synop_rl_noop_weight_sync_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return NoOpWeightSync(raw);
    }

    [[nodiscard]] Expected<SynopRlWeightSyncReceipt> sync_weights(
        uint64_t generation,
        size_t param_count
    ) const noexcept {
        SynopRlWeightSyncReceipt receipt{};
        const SynopStatus st =
            synop_rl_noop_weight_sync_sync(handle_, generation, nullptr, param_count, &receipt);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return receipt;
    }

    [[nodiscard]] Expected<SynopRlWeightSyncReceipt> sync_weights(
        uint64_t generation,
        std::span<const std::string> param_names
    ) const {
        std::vector<const char*> ptrs;
        ptrs.reserve(param_names.size());
        for (const auto& s : param_names) {
            ptrs.push_back(s.c_str());
        }
        SynopRlWeightSyncReceipt receipt{};
        const SynopStatus st = synop_rl_noop_weight_sync_sync(
            handle_, generation, ptrs.empty() ? nullptr : ptrs.data(), ptrs.size(), &receipt
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return receipt;
    }

private:
    SynopNoOpWeightSyncHandle* handle_;
};

static_assert(
    sizeof(NoOpWeightSync) == sizeof(void*),
    "synop::rl::NoOpWeightSync must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopCachedRefPolicyHandle`.
class CachedRefPolicy {
public:
    CachedRefPolicy() noexcept : handle_(nullptr) {}
    explicit CachedRefPolicy(SynopCachedRefPolicyHandle* raw) noexcept : handle_(raw) {}

    CachedRefPolicy(CachedRefPolicy&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    CachedRefPolicy& operator=(CachedRefPolicy&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    CachedRefPolicy(const CachedRefPolicy&) = delete;
    CachedRefPolicy& operator=(const CachedRefPolicy&) = delete;

    ~CachedRefPolicy() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_cached_ref_policy_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopCachedRefPolicyHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopCachedRefPolicyHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<CachedRefPolicy> create() noexcept {
        SynopCachedRefPolicyHandle* raw = nullptr;
        const SynopStatus st = synop_rl_cached_ref_policy_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CachedRefPolicy(raw);
    }

    [[nodiscard]] Expected<void> insert_token_sample(
        uint64_t sample_id,
        uint64_t group_id,
        std::span<const uint32_t> prompt_ids,
        std::span<const uint32_t> response_ids,
        std::span<const float> old_log_probs,
        std::span<const float> ref_log_probs = {}
    ) noexcept {
        const float* ref_ptr = nullptr;
        if (!ref_log_probs.empty()) {
            if (ref_log_probs.size() != old_log_probs.size()) {
                return ErrorInfo::make(
                    SYNOP_ERR_INVALID_ARG, "CachedRefPolicy ref_log_probs length mismatch"
                );
            }
            ref_ptr = ref_log_probs.data();
        }
        const SynopStatus st = synop_rl_cached_ref_policy_insert_token_sample(
            handle_,
            sample_id,
            group_id,
            prompt_ids.data(),
            prompt_ids.size(),
            response_ids.data(),
            response_ids.size(),
            old_log_probs.data(),
            ref_ptr,
            old_log_probs.size()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_rl_cached_ref_policy_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<std::vector<float>> lookup(uint64_t sample_id) const {
        size_t n = 0;
        SynopStatus st = synop_rl_cached_ref_policy_lookup(handle_, sample_id, nullptr, 0, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        std::vector<float> out(n, 0.0f);
        if (n > 0) {
            st = synop_rl_cached_ref_policy_lookup(handle_, sample_id, out.data(), out.size(), &n);
            if (st != SYNOP_OK) {
                return ErrorInfo::from_last_error(st);
            }
        }
        return out;
    }

private:
    SynopCachedRefPolicyHandle* handle_;
};

static_assert(
    sizeof(CachedRefPolicy) == sizeof(void*),
    "synop::rl::CachedRefPolicy must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopCompositeRewardHandle` (backed by `FnReward`).
class CompositeReward {
public:
    CompositeReward() noexcept : handle_(nullptr) {}
    explicit CompositeReward(SynopCompositeRewardHandle* raw) noexcept : handle_(raw) {}

    CompositeReward(CompositeReward&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    CompositeReward& operator=(CompositeReward&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    CompositeReward(const CompositeReward&) = delete;
    CompositeReward& operator=(const CompositeReward&) = delete;

    ~CompositeReward() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_composite_reward_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopCompositeRewardHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopCompositeRewardHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<CompositeReward> create() noexcept {
        SynopCompositeRewardHandle* raw = nullptr;
        const SynopStatus st = synop_rl_composite_reward_new(&raw);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return CompositeReward(raw);
    }

    [[nodiscard]] Expected<size_t> len() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_rl_composite_reward_len(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<void> add_raw(
        std::string_view name,
        float weight,
        SynopRlRewardSampleFn cb,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) {
        std::string name_z(name);
        const SynopStatus st = synop_rl_composite_reward_add_fn(
            handle_, name_z.c_str(), weight, cb, user_data, drop_fn
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return {};
    }

    /// Zero-allocation registration of a caller-owned functor `Expected<float>(const SampleView&)`.
    template <typename RewardFn>
    [[nodiscard]] Expected<void> add_borrowed(
        std::string_view name,
        float weight,
        RewardFn& fn
    ) {
        struct Thunk {
            static SynopStatus call(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* pids,
                size_t plen,
                const uint32_t* rids,
                size_t rlen,
                const float* olps,
                size_t olen,
                void* ud,
                float* out_score
            ) noexcept {
                return detail::invoke_reward_fn(
                    *static_cast<RewardFn*>(ud),
                    sid,
                    gid,
                    pids,
                    plen,
                    rids,
                    rlen,
                    olps,
                    olen,
                    out_score
                );
            }
        };
        return add_raw(name, weight, &Thunk::call, static_cast<void*>(&fn), nullptr);
    }

    /// Owning registration of any functor/lambda `Expected<float>(const SampleView&)`.
    template <typename RewardFn>
    [[nodiscard]] Expected<void> add(std::string_view name, float weight, RewardFn&& fn) {
        using Decayed = std::decay_t<RewardFn>;
        auto* owned = new (std::nothrow) Decayed(std::forward<RewardFn>(fn));
        if (owned == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate reward functor");
        }
        struct Thunk {
            static SynopStatus call(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* pids,
                size_t plen,
                const uint32_t* rids,
                size_t rlen,
                const float* olps,
                size_t olen,
                void* ud,
                float* out_score
            ) noexcept {
                return detail::invoke_reward_fn(
                    *static_cast<Decayed*>(ud),
                    sid,
                    gid,
                    pids,
                    plen,
                    rids,
                    rlen,
                    olps,
                    olen,
                    out_score
                );
            }
        };
        auto res = add_raw(
            name,
            weight,
            &Thunk::call,
            static_cast<void*>(owned),
            &detail::destroy_heap_bundle<Decayed>
        );
        if (!res) {
            delete owned;
        }
        return res;
    }

    [[nodiscard]] Expected<std::vector<float>> score(
        std::span<const TokenRolloutSample> samples
    ) const {
        std::vector<uint64_t> sids;
        std::vector<uint64_t> gids;
        std::vector<uint32_t> pflat;
        std::vector<size_t> plens;
        std::vector<uint32_t> rflat;
        std::vector<size_t> rlens;
        std::vector<float> oflat;
        std::vector<size_t> olens;
        sids.reserve(samples.size());
        gids.reserve(samples.size());
        plens.reserve(samples.size());
        rlens.reserve(samples.size());
        olens.reserve(samples.size());
        bool has_olp = false;
        for (const auto& s : samples) {
            sids.push_back(s.sample_id);
            gids.push_back(s.group_id);
            plens.push_back(s.prompt_ids.size());
            pflat.insert(pflat.end(), s.prompt_ids.begin(), s.prompt_ids.end());
            rlens.push_back(s.response_ids.size());
            rflat.insert(rflat.end(), s.response_ids.begin(), s.response_ids.end());
            if (!s.old_log_probs.empty()) {
                has_olp = true;
            }
        }
        if (has_olp) {
            for (const auto& s : samples) {
                if (s.old_log_probs.empty()) {
                    olens.push_back(s.response_ids.size());
                    oflat.insert(oflat.end(), s.response_ids.size(), 0.0f);
                } else {
                    olens.push_back(s.old_log_probs.size());
                    oflat.insert(oflat.end(), s.old_log_probs.begin(), s.old_log_probs.end());
                }
            }
        }
        std::vector<float> scores(samples.size(), 0.0f);
        const SynopStatus st = synop_rl_composite_reward_score_tokens(
            handle_,
            sids.data(),
            gids.data(),
            pflat.data(),
            plens.data(),
            rflat.data(),
            rlens.data(),
            has_olp ? oflat.data() : nullptr,
            has_olp ? olens.data() : nullptr,
            samples.size(),
            scores.data()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return scores;
    }

private:
    SynopCompositeRewardHandle* handle_;
};

static_assert(
    sizeof(CompositeReward) == sizeof(void*),
    "synop::rl::CompositeReward must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopSyncVecEnvHandle`.
class SyncVecEnv {
public:
    SyncVecEnv() noexcept : handle_(nullptr) {}
    explicit SyncVecEnv(SynopSyncVecEnvHandle* raw) noexcept : handle_(raw) {}

    SyncVecEnv(SyncVecEnv&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    SyncVecEnv& operator=(SyncVecEnv&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    SyncVecEnv(const SyncVecEnv&) = delete;
    SyncVecEnv& operator=(const SyncVecEnv&) = delete;

    ~SyncVecEnv() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_sync_vec_env_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopSyncVecEnvHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopSyncVecEnvHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<SyncVecEnv> create_raw(
        size_t num_envs,
        size_t obs_dim,
        size_t action_dim,
        SynopRlEnvResetFn reset_fn,
        SynopRlEnvStepFn step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopSyncVecEnvHandle* raw = nullptr;
        const SynopStatus st = synop_rl_sync_vec_env_new(
            num_envs, obs_dim, action_dim, reset_fn, step_fn, user_data, drop_fn, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SyncVecEnv(raw);
    }

    /// Creates a `SyncVecEnv` driven by C++20 functors:
    /// - `reset_fn(size_t env_idx, std::optional<uint64_t> seed, std::span<float> out_obs) -> Expected<void>`
    /// - `step_fn(size_t env_idx, std::span<const float> action, std::span<float> out_obs) -> Expected<EnvStepOutput>`
    template <typename ResetFn, typename StepFn>
    [[nodiscard]] static Expected<SyncVecEnv> create(
        size_t num_envs,
        size_t obs_dim,
        size_t action_dim,
        ResetFn&& reset_fn,
        StepFn&& step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<ResetFn> reset;
            std::decay_t<StepFn> step;
        };
        auto* bundle = new (std::nothrow)
            Bundle{std::forward<ResetFn>(reset_fn), std::forward<StepFn>(step_fn)};
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate SyncVecEnv callback bundle");
        }
        struct Thunk {
            static SynopStatus on_reset(
                size_t env_idx,
                bool has_seed,
                uint64_t seed,
                void* ud,
                float* out_obs,
                size_t obs_len
            ) noexcept {
                auto* b = static_cast<Bundle*>(ud);
                const Expected<void> res = b->reset(
                    env_idx,
                    has_seed ? std::optional<uint64_t>(seed) : std::nullopt,
                    std::span<float>(out_obs, obs_len)
                );
                return res ? SYNOP_OK : res.error().code;
            }
            static SynopStatus on_step(
                size_t env_idx,
                const float* act,
                size_t act_len,
                void* ud,
                float* out_obs,
                size_t obs_len,
                float* out_reward,
                bool* out_terminated,
                bool* out_truncated
            ) noexcept {
                auto* b = static_cast<Bundle*>(ud);
                const Expected<EnvStepOutput> res = b->step(
                    env_idx,
                    std::span<const float>(act, act_len),
                    std::span<float>(out_obs, obs_len)
                );
                if (!res) {
                    return res.error().code;
                }
                *out_reward = res.value().reward;
                *out_terminated = res.value().terminated;
                *out_truncated = res.value().truncated;
                return SYNOP_OK;
            }
        };
        auto out = create_raw(
            num_envs,
            obs_dim,
            action_dim,
            &Thunk::on_reset,
            &Thunk::on_step,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    [[nodiscard]] Expected<size_t> num_envs() const noexcept {
        size_t n = 0;
        const SynopStatus st = synop_rl_sync_vec_env_num_envs(handle_, &n);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return n;
    }

    [[nodiscard]] Expected<size_t> obs_dim() const noexcept {
        size_t d = 0;
        const SynopStatus st = synop_rl_sync_vec_env_obs_dim(handle_, &d);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return d;
    }

    [[nodiscard]] Expected<size_t> action_dim() const noexcept {
        size_t d = 0;
        const SynopStatus st = synop_rl_sync_vec_env_action_dim(handle_, &d);
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return d;
    }

    [[nodiscard]] Expected<std::vector<float>> reset_all(
        std::optional<uint64_t> seed = std::nullopt
    ) {
        auto n = num_envs();
        if (!n) {
            return n.error();
        }
        auto d = obs_dim();
        if (!d) {
            return d.error();
        }
        std::vector<float> obs(n.value() * d.value(), 0.0f);
        const SynopStatus st = synop_rl_sync_vec_env_reset_all(
            handle_, seed.has_value(), seed.value_or(0), obs.data(), obs.size()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return obs;
    }

    [[nodiscard]] Expected<VecEnvStepResult> step_all(std::span<const float> actions_flat) {
        auto n = num_envs();
        if (!n) {
            return n.error();
        }
        auto d = obs_dim();
        if (!d) {
            return d.error();
        }
        VecEnvStepResult res{};
        res.obs_flat.resize(n.value() * d.value(), 0.0f);
        res.steps.resize(n.value());
        const SynopStatus st = synop_rl_sync_vec_env_step_all(
            handle_,
            actions_flat.data(),
            actions_flat.size(),
            res.obs_flat.data(),
            res.obs_flat.size(),
            res.steps.data(),
            res.steps.size()
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return res;
    }

private:
    SynopSyncVecEnvHandle* handle_;
};

static_assert(
    sizeof(SyncVecEnv) == sizeof(void*),
    "synop::rl::SyncVecEnv must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// 10. Live Callback-Bridged RL Trainers (`GrpoTrainer`, `PpoTrainer`,
//     `DpoTrainer`, `SftTrainer`, `OpdTrainer`, `RewardTrainer`)
// ============================================================================

/// 8-byte move-only RAII wrapper around `SynopGrpoTrainerHandle`.
class GrpoTrainer {
public:
    GrpoTrainer() noexcept : handle_(nullptr) {}
    explicit GrpoTrainer(SynopGrpoTrainerHandle* raw) noexcept : handle_(raw) {}

    GrpoTrainer(GrpoTrainer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    GrpoTrainer& operator=(GrpoTrainer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    GrpoTrainer(const GrpoTrainer&) = delete;
    GrpoTrainer& operator=(const GrpoTrainer&) = delete;

    ~GrpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_grpo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopGrpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopGrpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<GrpoTrainer> create_raw(
        const SynopRlGrpoConfig& config,
        SynopRlSampleVecFn policy_log_probs_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        SynopRlRolloutSampleFn rollout_fn,
        SynopRlRewardSampleFn reward_fn,
        SynopRlSampleVecFn ref_log_probs_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopGrpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_grpo_trainer_new(
            &config,
            policy_log_probs_fn,
            policy_apply_step_fn,
            rollout_fn,
            reward_fn,
            ref_log_probs_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return GrpoTrainer(raw);
    }

    template <typename LogProbFn, typename ApplyStepFn, typename RolloutFn, typename RewardFn>
    [[nodiscard]] static Expected<GrpoTrainer> create(
        const SynopRlGrpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        RewardFn&& reward_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<RewardFn> reward;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<RewardFn>(reward_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate GrpoTrainer callback bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const uint32_t* p,
                size_t pl,
                size_t gi,
                void* ud,
                uint32_t* orid,
                float* oolp,
                float* orlp,
                float* oval,
                size_t cap,
                size_t* olen,
                bool* href,
                bool* hval
            ) noexcept {
                return detail::invoke_rollout_fn(
                    static_cast<Bundle*>(ud)->rollout,
                    pid,
                    p,
                    pl,
                    gi,
                    orid,
                    oolp,
                    orlp,
                    oval,
                    cap,
                    olen,
                    href,
                    hval
                );
            }
            static SynopStatus reward(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out_s
            ) noexcept {
                return detail::invoke_reward_fn(
                    static_cast<Bundle*>(ud)->reward, sid, gid, p, pl, r, rl, o, ol, out_s
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::reward,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    template <
        typename LogProbFn,
        typename ApplyStepFn,
        typename RolloutFn,
        typename RewardFn,
        typename RefFn>
    [[nodiscard]] static Expected<GrpoTrainer> create_with_ref(
        const SynopRlGrpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        RewardFn&& reward_fn,
        RefFn&& ref_log_probs_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<RewardFn> reward;
            std::decay_t<RefFn> ref;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<RewardFn>(reward_fn),
            std::forward<RefFn>(ref_log_probs_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate GrpoTrainer callback bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const uint32_t* p,
                size_t pl,
                size_t gi,
                void* ud,
                uint32_t* orid,
                float* oolp,
                float* orlp,
                float* oval,
                size_t cap,
                size_t* olen,
                bool* href,
                bool* hval
            ) noexcept {
                return detail::invoke_rollout_fn(
                    static_cast<Bundle*>(ud)->rollout,
                    pid,
                    p,
                    pl,
                    gi,
                    orid,
                    oolp,
                    orlp,
                    oval,
                    cap,
                    olen,
                    href,
                    hval
                );
            }
            static SynopStatus reward(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out_s
            ) noexcept {
                return detail::invoke_reward_fn(
                    static_cast<Bundle*>(ud)->reward, sid, gid, p, pl, r, rl, o, ol, out_s
                );
            }
            static SynopStatus ref(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->ref, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::reward,
            &Thunk::ref,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const RolloutPrompt> prompts) {
        const auto flat = detail::flatten_prompts(prompts);
        SynopRlStepSummary summary{};
        const SynopStatus st = synop_rl_grpo_trainer_step(
            handle_,
            flat.ids.data(),
            flat.tokens_flat.data(),
            flat.lens.data(),
            prompts.size(),
            &summary
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return summary;
    }

private:
    SynopGrpoTrainerHandle* handle_;
};

static_assert(
    sizeof(GrpoTrainer) == sizeof(void*),
    "synop::rl::GrpoTrainer must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopPpoTrainerHandle`.
class PpoTrainer {
public:
    PpoTrainer() noexcept : handle_(nullptr) {}
    explicit PpoTrainer(SynopPpoTrainerHandle* raw) noexcept : handle_(raw) {}

    PpoTrainer(PpoTrainer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    PpoTrainer& operator=(PpoTrainer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    PpoTrainer(const PpoTrainer&) = delete;
    PpoTrainer& operator=(const PpoTrainer&) = delete;

    ~PpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_ppo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopPpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopPpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<PpoTrainer> create_raw(
        const SynopRlPpoConfig& config,
        SynopRlSampleVecFn policy_log_probs_fn,
        SynopRlSampleVecFn policy_values_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        SynopRlRolloutSampleFn rollout_fn,
        SynopRlRewardSampleFn reward_fn,
        SynopRlSampleVecFn ref_log_probs_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopPpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_ppo_trainer_new(
            &config,
            policy_log_probs_fn,
            policy_values_fn,
            policy_apply_step_fn,
            rollout_fn,
            reward_fn,
            ref_log_probs_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return PpoTrainer(raw);
    }

    template <
        typename LogProbFn,
        typename ValueFn,
        typename ApplyStepFn,
        typename RolloutFn,
        typename RewardFn>
    [[nodiscard]] static Expected<PpoTrainer> create(
        const SynopRlPpoConfig& config,
        LogProbFn&& log_probs_fn,
        ValueFn&& values_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        RewardFn&& reward_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ValueFn> val;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<RewardFn> reward;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ValueFn>(values_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<RewardFn>(reward_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate PpoTrainer callback bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus val(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->val, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const uint32_t* p,
                size_t pl,
                size_t gi,
                void* ud,
                uint32_t* orid,
                float* oolp,
                float* orlp,
                float* oval,
                size_t cap,
                size_t* olen,
                bool* href,
                bool* hval
            ) noexcept {
                return detail::invoke_rollout_fn(
                    static_cast<Bundle*>(ud)->rollout,
                    pid,
                    p,
                    pl,
                    gi,
                    orid,
                    oolp,
                    orlp,
                    oval,
                    cap,
                    olen,
                    href,
                    hval
                );
            }
            static SynopStatus reward(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out_s
            ) noexcept {
                return detail::invoke_reward_fn(
                    static_cast<Bundle*>(ud)->reward, sid, gid, p, pl, r, rl, o, ol, out_s
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::val,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::reward,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const RolloutPrompt> prompts) {
        const auto flat = detail::flatten_prompts(prompts);
        SynopRlStepSummary summary{};
        const SynopStatus st = synop_rl_ppo_trainer_step(
            handle_,
            flat.ids.data(),
            flat.tokens_flat.data(),
            flat.lens.data(),
            prompts.size(),
            &summary
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return summary;
    }

private:
    SynopPpoTrainerHandle* handle_;
};

static_assert(
    sizeof(PpoTrainer) == sizeof(void*),
    "synop::rl::PpoTrainer must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopDpoTrainerHandle`.
class DpoTrainer {
public:
    DpoTrainer() noexcept : handle_(nullptr) {}
    explicit DpoTrainer(SynopDpoTrainerHandle* raw) noexcept : handle_(raw) {}

    DpoTrainer(DpoTrainer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    DpoTrainer& operator=(DpoTrainer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    DpoTrainer(const DpoTrainer&) = delete;
    DpoTrainer& operator=(const DpoTrainer&) = delete;

    ~DpoTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_dpo_trainer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopDpoTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopDpoTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<DpoTrainer> create_raw(
        const SynopRlDpoConfig& config,
        SynopRlSampleVecFn policy_log_probs_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        SynopRlSampleVecFn ref_log_probs_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopDpoTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_dpo_trainer_new(
            &config,
            policy_log_probs_fn,
            policy_apply_step_fn,
            ref_log_probs_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return DpoTrainer(raw);
    }

    template <typename LogProbFn, typename ApplyStepFn>
    [[nodiscard]] static Expected<DpoTrainer> create(
        const SynopRlDpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate DpoTrainer callback bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    template <typename LogProbFn, typename ApplyStepFn, typename RefFn>
    [[nodiscard]] static Expected<DpoTrainer> create_with_ref(
        const SynopRlDpoConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn,
        RefFn&& ref_log_probs_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RefFn> ref;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RefFn>(ref_log_probs_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate DpoTrainer callback bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus ref(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->ref, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            &Thunk::ref,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const PreferencePairInput> pairs) {
        std::vector<uint64_t> pids;
        std::vector<uint32_t> pflat;
        std::vector<size_t> plens;
        std::vector<uint32_t> cflat;
        std::vector<float> cref_flat;
        std::vector<size_t> clens;
        std::vector<uint32_t> rflat;
        std::vector<float> rref_flat;
        std::vector<size_t> rlens;
        pids.reserve(pairs.size());
        plens.reserve(pairs.size());
        clens.reserve(pairs.size());
        rlens.reserve(pairs.size());
        bool has_cref = !pairs.empty() && !pairs[0].chosen_ref_log_probs.empty();
        bool has_rref = !pairs.empty() && !pairs[0].rejected_ref_log_probs.empty();
        for (const auto& pair : pairs) {
            pids.push_back(pair.prompt_id);
            plens.push_back(pair.prompt_ids.size());
            pflat.insert(pflat.end(), pair.prompt_ids.begin(), pair.prompt_ids.end());
            clens.push_back(pair.chosen_ids.size());
            cflat.insert(cflat.end(), pair.chosen_ids.begin(), pair.chosen_ids.end());
            rlens.push_back(pair.rejected_ids.size());
            rflat.insert(rflat.end(), pair.rejected_ids.begin(), pair.rejected_ids.end());
            if (has_cref) {
                if (pair.chosen_ref_log_probs.size() != pair.chosen_ids.size()) {
                    return ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG, "chosen_ref_log_probs length mismatch"
                    );
                }
                cref_flat.insert(
                    cref_flat.end(),
                    pair.chosen_ref_log_probs.begin(),
                    pair.chosen_ref_log_probs.end()
                );
            }
            if (has_rref) {
                if (pair.rejected_ref_log_probs.size() != pair.rejected_ids.size()) {
                    return ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG, "rejected_ref_log_probs length mismatch"
                    );
                }
                rref_flat.insert(
                    rref_flat.end(),
                    pair.rejected_ref_log_probs.begin(),
                    pair.rejected_ref_log_probs.end()
                );
            }
        }
        SynopRlStepSummary summary{};
        const SynopStatus st = synop_rl_dpo_trainer_step(
            handle_,
            pids.data(),
            pflat.data(),
            plens.data(),
            cflat.data(),
            has_cref ? cref_flat.data() : nullptr,
            clens.data(),
            rflat.data(),
            has_rref ? rref_flat.data() : nullptr,
            rlens.data(),
            pairs.size(),
            &summary
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return summary;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> kto_step(std::span<const KtoSampleInput> batch) {
        std::vector<uint64_t> pids;
        std::vector<uint32_t> pflat;
        std::vector<size_t> plens;
        std::vector<uint32_t> rflat;
        std::vector<float> ref_flat;
        std::vector<size_t> rlens;
        std::vector<uint8_t> des;
        pids.reserve(batch.size());
        plens.reserve(batch.size());
        rlens.reserve(batch.size());
        des.reserve(batch.size());
        bool has_ref = !batch.empty() && !batch[0].ref_log_probs.empty();
        for (const auto& s : batch) {
            pids.push_back(s.prompt_id);
            plens.push_back(s.prompt_ids.size());
            pflat.insert(pflat.end(), s.prompt_ids.begin(), s.prompt_ids.end());
            rlens.push_back(s.response_ids.size());
            rflat.insert(rflat.end(), s.response_ids.begin(), s.response_ids.end());
            des.push_back(s.desirable ? 1u : 0u);
            if (has_ref) {
                if (s.ref_log_probs.size() != s.response_ids.size()) {
                    return ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG, "KTO ref_log_probs length mismatch"
                    );
                }
                ref_flat.insert(ref_flat.end(), s.ref_log_probs.begin(), s.ref_log_probs.end());
            }
        }
        SynopRlStepSummary summary{};
        const SynopStatus st = synop_rl_dpo_trainer_kto_step(
            handle_,
            pids.data(),
            pflat.data(),
            plens.data(),
            rflat.data(),
            has_ref ? ref_flat.data() : nullptr,
            rlens.data(),
            des.data(),
            batch.size(),
            &summary
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return summary;
    }

private:
    SynopDpoTrainerHandle* handle_;
};

static_assert(
    sizeof(DpoTrainer) == sizeof(void*),
    "synop::rl::DpoTrainer must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopSftTrainerHandle`.
class SftTrainer {
public:
    SftTrainer() noexcept : handle_(nullptr) {}
    explicit SftTrainer(SynopSftTrainerHandle* raw) noexcept : handle_(raw) {}

    SftTrainer(SftTrainer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    SftTrainer& operator=(SftTrainer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    SftTrainer(const SftTrainer&) = delete;
    SftTrainer& operator=(const SftTrainer&) = delete;

    ~SftTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_sft_trainer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopSftTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopSftTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<SftTrainer> create_raw(
        const SynopRlSftConfig& config,
        SynopRlSampleVecFn policy_log_probs_fn,
        SynopRlApplyStepFn policy_apply_step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopSftTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_sft_trainer_new(
            &config, policy_log_probs_fn, policy_apply_step_fn, user_data, drop_fn, &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return SftTrainer(raw);
    }

    template <typename LogProbFn, typename ApplyStepFn>
    [[nodiscard]] static Expected<SftTrainer> create(
        const SynopRlSftConfig& config,
        LogProbFn&& log_probs_fn,
        ApplyStepFn&& apply_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ApplyStepFn> apply;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(log_probs_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate SftTrainer callback bundle");
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::apply,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const SftSampleInput> batch) {
        std::vector<uint32_t> iflat;
        std::vector<size_t> ilens;
        std::vector<uint32_t> tflat;
        std::vector<uint8_t> mflat;
        std::vector<size_t> tlens;
        ilens.reserve(batch.size());
        tlens.reserve(batch.size());
        for (const auto& s : batch) {
            if (s.target_ids.size() != s.loss_mask.size()) {
                return ErrorInfo::make(
                    SYNOP_ERR_INVALID_ARG, "SftSampleInput target_ids/loss_mask length mismatch"
                );
            }
            ilens.push_back(s.input_ids.size());
            iflat.insert(iflat.end(), s.input_ids.begin(), s.input_ids.end());
            tlens.push_back(s.target_ids.size());
            tflat.insert(tflat.end(), s.target_ids.begin(), s.target_ids.end());
            mflat.insert(mflat.end(), s.loss_mask.begin(), s.loss_mask.end());
        }
        SynopRlStepSummary summary{};
        const SynopStatus st = synop_rl_sft_trainer_step(
            handle_,
            iflat.data(),
            ilens.data(),
            tflat.data(),
            mflat.data(),
            tlens.data(),
            batch.size(),
            &summary
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return summary;
    }

private:
    SynopSftTrainerHandle* handle_;
};

static_assert(
    sizeof(SftTrainer) == sizeof(void*),
    "synop::rl::SftTrainer must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopOpdTrainerHandle`.
class OpdTrainer {
public:
    OpdTrainer() noexcept : handle_(nullptr) {}
    explicit OpdTrainer(SynopOpdTrainerHandle* raw) noexcept : handle_(raw) {}

    OpdTrainer(OpdTrainer&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    OpdTrainer& operator=(OpdTrainer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    OpdTrainer(const OpdTrainer&) = delete;
    OpdTrainer& operator=(const OpdTrainer&) = delete;

    ~OpdTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_opd_trainer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopOpdTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopOpdTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<OpdTrainer> create_raw(
        const SynopRlOpdConfig& config,
        SynopRlSampleVecFn student_log_probs_fn,
        SynopRlApplyStepFn student_apply_step_fn,
        SynopRlRolloutSampleFn rollout_fn,
        SynopRlSampleVecFn teacher_log_probs_fn,
        SynopRlRewardSampleFn reward_fn = nullptr,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopOpdTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_opd_trainer_new(
            &config,
            student_log_probs_fn,
            student_apply_step_fn,
            rollout_fn,
            teacher_log_probs_fn,
            reward_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return OpdTrainer(raw);
    }

    template <
        typename StudentLogProbFn,
        typename ApplyStepFn,
        typename RolloutFn,
        typename TeacherLogProbFn>
    [[nodiscard]] static Expected<OpdTrainer> create(
        const SynopRlOpdConfig& config,
        StudentLogProbFn&& student_lp_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        TeacherLogProbFn&& teacher_lp_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<StudentLogProbFn> slp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<TeacherLogProbFn> tlp;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<StudentLogProbFn>(student_lp_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<TeacherLogProbFn>(teacher_lp_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate OpdTrainer callback bundle");
        }
        struct Thunk {
            static SynopStatus slp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->slp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const uint32_t* p,
                size_t pl,
                size_t gi,
                void* ud,
                uint32_t* orid,
                float* oolp,
                float* orlp,
                float* oval,
                size_t cap,
                size_t* olen,
                bool* href,
                bool* hval
            ) noexcept {
                return detail::invoke_rollout_fn(
                    static_cast<Bundle*>(ud)->rollout,
                    pid,
                    p,
                    pl,
                    gi,
                    orid,
                    oolp,
                    orlp,
                    oval,
                    cap,
                    olen,
                    href,
                    hval
                );
            }
            static SynopStatus tlp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->tlp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::slp,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::tlp,
            nullptr,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    template <
        typename StudentLogProbFn,
        typename ApplyStepFn,
        typename RolloutFn,
        typename TeacherLogProbFn,
        typename RewardFn>
    [[nodiscard]] static Expected<OpdTrainer> create_hybrid(
        const SynopRlOpdConfig& config,
        StudentLogProbFn&& student_lp_fn,
        ApplyStepFn&& apply_step_fn,
        RolloutFn&& rollout_fn,
        TeacherLogProbFn&& teacher_lp_fn,
        RewardFn&& reward_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<StudentLogProbFn> slp;
            std::decay_t<ApplyStepFn> apply;
            std::decay_t<RolloutFn> rollout;
            std::decay_t<TeacherLogProbFn> tlp;
            std::decay_t<RewardFn> reward;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<StudentLogProbFn>(student_lp_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
            std::forward<RolloutFn>(rollout_fn),
            std::forward<TeacherLogProbFn>(teacher_lp_fn),
            std::forward<RewardFn>(reward_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(SYNOP_ERR_RL, "failed to allocate OpdTrainer callback bundle");
        }
        struct Thunk {
            static SynopStatus slp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->slp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
            static SynopStatus rollout(
                uint64_t pid,
                const uint32_t* p,
                size_t pl,
                size_t gi,
                void* ud,
                uint32_t* orid,
                float* oolp,
                float* orlp,
                float* oval,
                size_t cap,
                size_t* olen,
                bool* href,
                bool* hval
            ) noexcept {
                return detail::invoke_rollout_fn(
                    static_cast<Bundle*>(ud)->rollout,
                    pid,
                    p,
                    pl,
                    gi,
                    orid,
                    oolp,
                    orlp,
                    oval,
                    cap,
                    olen,
                    href,
                    hval
                );
            }
            static SynopStatus tlp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->tlp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus reward(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out_s
            ) noexcept {
                return detail::invoke_reward_fn(
                    static_cast<Bundle*>(ud)->reward, sid, gid, p, pl, r, rl, o, ol, out_s
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::slp,
            &Thunk::apply,
            &Thunk::rollout,
            &Thunk::tlp,
            &Thunk::reward,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const RolloutPrompt> prompts) {
        const auto flat = detail::flatten_prompts(prompts);
        SynopRlStepSummary summary{};
        const SynopStatus st = synop_rl_opd_trainer_step(
            handle_,
            flat.ids.data(),
            flat.tokens_flat.data(),
            flat.lens.data(),
            prompts.size(),
            &summary
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return summary;
    }

private:
    SynopOpdTrainerHandle* handle_;
};

static_assert(
    sizeof(OpdTrainer) == sizeof(void*),
    "synop::rl::OpdTrainer must be an 8-byte zero-overhead RAII handle"
);

/// 8-byte move-only RAII wrapper around `SynopRewardTrainerHandle`.
class RewardTrainer {
public:
    RewardTrainer() noexcept : handle_(nullptr) {}
    explicit RewardTrainer(SynopRewardTrainerHandle* raw) noexcept : handle_(raw) {}

    RewardTrainer(RewardTrainer&& other) noexcept
        : handle_(std::exchange(other.handle_, nullptr)) {}
    RewardTrainer& operator=(RewardTrainer&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    RewardTrainer(const RewardTrainer&) = delete;
    RewardTrainer& operator=(const RewardTrainer&) = delete;

    ~RewardTrainer() noexcept { reset(); }

    void reset() noexcept {
        if (handle_ != nullptr) {
            synop_rl_reward_trainer_free(handle_);
            handle_ = nullptr;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] SynopRewardTrainerHandle* raw_handle() noexcept { return handle_; }
    [[nodiscard]] const SynopRewardTrainerHandle* raw_handle() const noexcept { return handle_; }

    [[nodiscard]] static Expected<RewardTrainer> create_raw(
        const SynopRlRewardConfig& config,
        SynopRlSampleVecFn model_log_probs_fn,
        SynopRlSampleVecFn model_values_fn,
        SynopRlApplyStepFn model_apply_step_fn,
        void* user_data = nullptr,
        SynopRlDropFn drop_fn = nullptr
    ) noexcept {
        SynopRewardTrainerHandle* raw = nullptr;
        const SynopStatus st = synop_rl_reward_trainer_new(
            &config,
            model_log_probs_fn,
            model_values_fn,
            model_apply_step_fn,
            user_data,
            drop_fn,
            &raw
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return RewardTrainer(raw);
    }

    template <typename LogProbFn, typename ValueFn, typename ApplyStepFn>
    [[nodiscard]] static Expected<RewardTrainer> create(
        const SynopRlRewardConfig& config,
        LogProbFn&& model_lp_fn,
        ValueFn&& model_values_fn,
        ApplyStepFn&& apply_step_fn
    ) noexcept {
        struct Bundle {
            std::decay_t<LogProbFn> lp;
            std::decay_t<ValueFn> val;
            std::decay_t<ApplyStepFn> apply;
        };
        auto* bundle = new (std::nothrow) Bundle{
            std::forward<LogProbFn>(model_lp_fn),
            std::forward<ValueFn>(model_values_fn),
            std::forward<ApplyStepFn>(apply_step_fn),
        };
        if (bundle == nullptr) {
            return ErrorInfo::make(
                SYNOP_ERR_RL, "failed to allocate RewardTrainer callback bundle"
            );
        }
        struct Thunk {
            static SynopStatus lp(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus val(
                uint64_t sid,
                uint64_t gid,
                const uint32_t* p,
                size_t pl,
                const uint32_t* r,
                size_t rl,
                const float* o,
                size_t ol,
                void* ud,
                float* out,
                size_t olen
            ) noexcept {
                return detail::invoke_sample_vec_fn(
                    static_cast<Bundle*>(ud)->val, sid, gid, p, pl, r, rl, o, ol, out, olen
                );
            }
            static SynopStatus apply(
                const float* g,
                const size_t* gl,
                size_t n,
                double lr,
                bool hc,
                double c,
                void* ud,
                double* gn,
                uint64_t* gen
            ) noexcept {
                return detail::invoke_apply_step_fn(
                    static_cast<Bundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
                );
            }
        };
        auto out = create_raw(
            config,
            &Thunk::lp,
            &Thunk::val,
            &Thunk::apply,
            static_cast<void*>(bundle),
            &detail::destroy_heap_bundle<Bundle>
        );
        if (!out) {
            delete bundle;
        }
        return out;
    }

    [[nodiscard]] Expected<SynopRlStepSummary> step(std::span<const PreferencePairInput> pairs) {
        std::vector<uint64_t> pids;
        std::vector<uint32_t> pflat;
        std::vector<size_t> plens;
        std::vector<uint32_t> cflat;
        std::vector<size_t> clens;
        std::vector<uint32_t> rflat;
        std::vector<size_t> rlens;
        pids.reserve(pairs.size());
        plens.reserve(pairs.size());
        clens.reserve(pairs.size());
        rlens.reserve(pairs.size());
        for (const auto& pair : pairs) {
            pids.push_back(pair.prompt_id);
            plens.push_back(pair.prompt_ids.size());
            pflat.insert(pflat.end(), pair.prompt_ids.begin(), pair.prompt_ids.end());
            clens.push_back(pair.chosen_ids.size());
            cflat.insert(cflat.end(), pair.chosen_ids.begin(), pair.chosen_ids.end());
            rlens.push_back(pair.rejected_ids.size());
            rflat.insert(rflat.end(), pair.rejected_ids.begin(), pair.rejected_ids.end());
        }
        SynopRlStepSummary summary{};
        const SynopStatus st = synop_rl_reward_trainer_step(
            handle_,
            pids.data(),
            pflat.data(),
            plens.data(),
            cflat.data(),
            clens.data(),
            rflat.data(),
            rlens.data(),
            pairs.size(),
            &summary
        );
        if (st != SYNOP_OK) {
            return ErrorInfo::from_last_error(st);
        }
        return summary;
    }

private:
    SynopRewardTrainerHandle* handle_;
};

static_assert(
    sizeof(RewardTrainer) == sizeof(void*),
    "synop::rl::RewardTrainer must be an 8-byte zero-overhead RAII handle"
);

// ============================================================================
// Zero-Allocation Stack-Scoped One-Shot Trainer Step Helpers (`-fno-exceptions`)
// ============================================================================

template <typename LogProbFn, typename ApplyStepFn, typename RolloutFn, typename RewardFn>
[[nodiscard]] inline Expected<SynopRlStepSummary> grpo_train_step(
    const SynopRlGrpoConfig& config,
    std::span<const RolloutPrompt> prompts,
    LogProbFn&& log_probs_fn,
    ApplyStepFn&& apply_step_fn,
    RolloutFn&& rollout_fn,
    RewardFn&& reward_fn
) {
    struct StackBundle {
        std::remove_reference_t<LogProbFn>* lp;
        std::remove_reference_t<ApplyStepFn>* apply;
        std::remove_reference_t<RolloutFn>* rollout;
        std::remove_reference_t<RewardFn>* reward;
    };
    StackBundle bundle{&log_probs_fn, &apply_step_fn, &rollout_fn, &reward_fn};
    struct Thunk {
        static SynopStatus lp(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
        static SynopStatus apply(
            const float* g,
            const size_t* gl,
            size_t n,
            double lr,
            bool hc,
            double c,
            void* ud,
            double* gn,
            uint64_t* gen
        ) noexcept {
            return detail::invoke_apply_step_fn(
                *static_cast<StackBundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
            );
        }
        static SynopStatus rollout(
            uint64_t pid,
            const uint32_t* p,
            size_t pl,
            size_t gi,
            void* ud,
            uint32_t* orid,
            float* oolp,
            float* orlp,
            float* oval,
            size_t cap,
            size_t* olen,
            bool* href,
            bool* hval
        ) noexcept {
            return detail::invoke_rollout_fn(
                *static_cast<StackBundle*>(ud)->rollout,
                pid,
                p,
                pl,
                gi,
                orid,
                oolp,
                orlp,
                oval,
                cap,
                olen,
                href,
                hval
            );
        }
        static SynopStatus reward(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out_s
        ) noexcept {
            return detail::invoke_reward_fn(
                *static_cast<StackBundle*>(ud)->reward, sid, gid, p, pl, r, rl, o, ol, out_s
            );
        }
    };
    auto trainer = GrpoTrainer::create_raw(
        config,
        &Thunk::lp,
        &Thunk::apply,
        &Thunk::rollout,
        &Thunk::reward,
        nullptr,
        static_cast<void*>(&bundle),
        nullptr
    );
    if (!trainer) {
        return trainer.error();
    }
    return trainer.value().step(prompts);
}

template <
    typename LogProbFn,
    typename ValueFn,
    typename ApplyStepFn,
    typename RolloutFn,
    typename RewardFn>
[[nodiscard]] inline Expected<SynopRlStepSummary> ppo_train_step(
    const SynopRlPpoConfig& config,
    std::span<const RolloutPrompt> prompts,
    LogProbFn&& log_probs_fn,
    ValueFn&& values_fn,
    ApplyStepFn&& apply_step_fn,
    RolloutFn&& rollout_fn,
    RewardFn&& reward_fn
) {
    struct StackBundle {
        std::remove_reference_t<LogProbFn>* lp;
        std::remove_reference_t<ValueFn>* val;
        std::remove_reference_t<ApplyStepFn>* apply;
        std::remove_reference_t<RolloutFn>* rollout;
        std::remove_reference_t<RewardFn>* reward;
    };
    StackBundle bundle{&log_probs_fn, &values_fn, &apply_step_fn, &rollout_fn, &reward_fn};
    struct Thunk {
        static SynopStatus lp(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
        static SynopStatus val(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->val, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
        static SynopStatus apply(
            const float* g,
            const size_t* gl,
            size_t n,
            double lr,
            bool hc,
            double c,
            void* ud,
            double* gn,
            uint64_t* gen
        ) noexcept {
            return detail::invoke_apply_step_fn(
                *static_cast<StackBundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
            );
        }
        static SynopStatus rollout(
            uint64_t pid,
            const uint32_t* p,
            size_t pl,
            size_t gi,
            void* ud,
            uint32_t* orid,
            float* oolp,
            float* orlp,
            float* oval,
            size_t cap,
            size_t* olen,
            bool* href,
            bool* hval
        ) noexcept {
            return detail::invoke_rollout_fn(
                *static_cast<StackBundle*>(ud)->rollout,
                pid,
                p,
                pl,
                gi,
                orid,
                oolp,
                orlp,
                oval,
                cap,
                olen,
                href,
                hval
            );
        }
        static SynopStatus reward(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out_s
        ) noexcept {
            return detail::invoke_reward_fn(
                *static_cast<StackBundle*>(ud)->reward, sid, gid, p, pl, r, rl, o, ol, out_s
            );
        }
    };
    auto trainer = PpoTrainer::create_raw(
        config,
        &Thunk::lp,
        &Thunk::val,
        &Thunk::apply,
        &Thunk::rollout,
        &Thunk::reward,
        nullptr,
        static_cast<void*>(&bundle),
        nullptr
    );
    if (!trainer) {
        return trainer.error();
    }
    return trainer.value().step(prompts);
}

template <typename LogProbFn, typename ApplyStepFn>
[[nodiscard]] inline Expected<SynopRlStepSummary> dpo_train_step(
    const SynopRlDpoConfig& config,
    std::span<const PreferencePairInput> pairs,
    LogProbFn&& log_probs_fn,
    ApplyStepFn&& apply_step_fn
) {
    struct StackBundle {
        std::remove_reference_t<LogProbFn>* lp;
        std::remove_reference_t<ApplyStepFn>* apply;
    };
    StackBundle bundle{&log_probs_fn, &apply_step_fn};
    struct Thunk {
        static SynopStatus lp(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
        static SynopStatus apply(
            const float* g,
            const size_t* gl,
            size_t n,
            double lr,
            bool hc,
            double c,
            void* ud,
            double* gn,
            uint64_t* gen
        ) noexcept {
            return detail::invoke_apply_step_fn(
                *static_cast<StackBundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
            );
        }
    };
    auto trainer = DpoTrainer::create_raw(
        config, &Thunk::lp, &Thunk::apply, nullptr, static_cast<void*>(&bundle), nullptr
    );
    if (!trainer) {
        return trainer.error();
    }
    return trainer.value().step(pairs);
}

template <typename LogProbFn, typename ApplyStepFn>
[[nodiscard]] inline Expected<SynopRlStepSummary> sft_train_step(
    const SynopRlSftConfig& config,
    std::span<const SftSampleInput> batch,
    LogProbFn&& log_probs_fn,
    ApplyStepFn&& apply_step_fn
) {
    struct StackBundle {
        std::remove_reference_t<LogProbFn>* lp;
        std::remove_reference_t<ApplyStepFn>* apply;
    };
    StackBundle bundle{&log_probs_fn, &apply_step_fn};
    struct Thunk {
        static SynopStatus lp(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
        static SynopStatus apply(
            const float* g,
            const size_t* gl,
            size_t n,
            double lr,
            bool hc,
            double c,
            void* ud,
            double* gn,
            uint64_t* gen
        ) noexcept {
            return detail::invoke_apply_step_fn(
                *static_cast<StackBundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
            );
        }
    };
    auto trainer = SftTrainer::create_raw(
        config, &Thunk::lp, &Thunk::apply, static_cast<void*>(&bundle), nullptr
    );
    if (!trainer) {
        return trainer.error();
    }
    return trainer.value().step(batch);
}

template <
    typename StudentLogProbFn,
    typename ApplyStepFn,
    typename RolloutFn,
    typename TeacherLogProbFn>
[[nodiscard]] inline Expected<SynopRlStepSummary> opd_train_step(
    const SynopRlOpdConfig& config,
    std::span<const RolloutPrompt> prompts,
    StudentLogProbFn&& student_lp_fn,
    ApplyStepFn&& apply_step_fn,
    RolloutFn&& rollout_fn,
    TeacherLogProbFn&& teacher_lp_fn
) {
    struct StackBundle {
        std::remove_reference_t<StudentLogProbFn>* slp;
        std::remove_reference_t<ApplyStepFn>* apply;
        std::remove_reference_t<RolloutFn>* rollout;
        std::remove_reference_t<TeacherLogProbFn>* tlp;
    };
    StackBundle bundle{&student_lp_fn, &apply_step_fn, &rollout_fn, &teacher_lp_fn};
    struct Thunk {
        static SynopStatus slp(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->slp, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
        static SynopStatus apply(
            const float* g,
            const size_t* gl,
            size_t n,
            double lr,
            bool hc,
            double c,
            void* ud,
            double* gn,
            uint64_t* gen
        ) noexcept {
            return detail::invoke_apply_step_fn(
                *static_cast<StackBundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
            );
        }
        static SynopStatus rollout(
            uint64_t pid,
            const uint32_t* p,
            size_t pl,
            size_t gi,
            void* ud,
            uint32_t* orid,
            float* oolp,
            float* orlp,
            float* oval,
            size_t cap,
            size_t* olen,
            bool* href,
            bool* hval
        ) noexcept {
            return detail::invoke_rollout_fn(
                *static_cast<StackBundle*>(ud)->rollout,
                pid,
                p,
                pl,
                gi,
                orid,
                oolp,
                orlp,
                oval,
                cap,
                olen,
                href,
                hval
            );
        }
        static SynopStatus tlp(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->tlp, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
    };
    auto trainer = OpdTrainer::create_raw(
        config,
        &Thunk::slp,
        &Thunk::apply,
        &Thunk::rollout,
        &Thunk::tlp,
        nullptr,
        static_cast<void*>(&bundle),
        nullptr
    );
    if (!trainer) {
        return trainer.error();
    }
    return trainer.value().step(prompts);
}

template <typename LogProbFn, typename ValueFn, typename ApplyStepFn>
[[nodiscard]] inline Expected<SynopRlStepSummary> reward_train_step(
    const SynopRlRewardConfig& config,
    std::span<const PreferencePairInput> pairs,
    LogProbFn&& model_lp_fn,
    ValueFn&& model_values_fn,
    ApplyStepFn&& apply_step_fn
) {
    struct StackBundle {
        std::remove_reference_t<LogProbFn>* lp;
        std::remove_reference_t<ValueFn>* val;
        std::remove_reference_t<ApplyStepFn>* apply;
    };
    StackBundle bundle{&model_lp_fn, &model_values_fn, &apply_step_fn};
    struct Thunk {
        static SynopStatus lp(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->lp, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
        static SynopStatus val(
            uint64_t sid,
            uint64_t gid,
            const uint32_t* p,
            size_t pl,
            const uint32_t* r,
            size_t rl,
            const float* o,
            size_t ol,
            void* ud,
            float* out,
            size_t olen
        ) noexcept {
            return detail::invoke_sample_vec_fn(
                *static_cast<StackBundle*>(ud)->val, sid, gid, p, pl, r, rl, o, ol, out, olen
            );
        }
        static SynopStatus apply(
            const float* g,
            const size_t* gl,
            size_t n,
            double lr,
            bool hc,
            double c,
            void* ud,
            double* gn,
            uint64_t* gen
        ) noexcept {
            return detail::invoke_apply_step_fn(
                *static_cast<StackBundle*>(ud)->apply, g, gl, n, lr, hc, c, gn, gen
            );
        }
    };
    auto trainer = RewardTrainer::create_raw(
        config, &Thunk::lp, &Thunk::val, &Thunk::apply, static_cast<void*>(&bundle), nullptr
    );
    if (!trainer) {
        return trainer.error();
    }
    return trainer.value().step(pairs);
}

// ============================================================================
// 11. RLCD Proper Scoring & Masked Agentic Surrogates (PPO / CISPO / GSPO)
// ============================================================================

[[nodiscard]] inline Expected<CalibratedDecisionLossOutput> calibrated_decision_loss(
    std::span<const double> candidate_logits,
    size_t target_class,
    ProperScoringRule rule = ProperScoringRule::Brier,
    std::span<const double> ref_logits = {},
    double kl_coef = 0.0,
    double temperature = 1.0
) {
    const double* ref_ptr = nullptr;
    if (!ref_logits.empty()) {
        if (ref_logits.size() != candidate_logits.size()) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "ref_logits length must match candidate_logits length"
            );
        }
        ref_ptr = ref_logits.data();
    }
    CalibratedDecisionLossOutput out{};
    out.probs.resize(candidate_logits.size(), 0.0);
    out.d_logits.resize(candidate_logits.size(), 0.0);
    const SynopStatus st = synop_rl_calibrated_decision_loss(
        candidate_logits.data(),
        ref_ptr,
        candidate_logits.size(),
        target_class,
        static_cast<uint32_t>(rule),
        kl_coef,
        temperature,
        out.probs.data(),
        out.d_logits.data(),
        &out.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> rlcd_reward(
    std::span<const double> probs,
    size_t target_class,
    ProperScoringRule rule = ProperScoringRule::Brier
) noexcept {
    double reward = 0.0;
    const SynopStatus st = synop_rl_rlcd_reward(
        probs.data(), probs.size(), target_class, static_cast<uint32_t>(rule), &reward
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return reward;
}

[[nodiscard]] inline Expected<PolicyLossResult> ppo_clip_loss_masked(
    std::span<const float> new_logp,
    std::span<const float> old_logp,
    std::span<const float> advantages,
    std::span<const float> mask,
    double clip_eps = 0.2
) {
    if (new_logp.size() != old_logp.size() || new_logp.size() != advantages.size() ||
        new_logp.size() != mask.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "ppo_clip_loss_masked length mismatch");
    }
    PolicyLossResult res{};
    res.log_prob_grads.resize(new_logp.size(), 0.0f);
    const SynopStatus st = synop_rl_ppo_clip_loss_masked(
        new_logp.data(),
        old_logp.data(),
        advantages.data(),
        mask.data(),
        new_logp.size(),
        clip_eps,
        res.log_prob_grads.data(),
        &res.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<PolicyLossResult> cispo_loss_masked(
    std::span<const float> new_logp,
    std::span<const float> old_logp,
    std::span<const float> advantages,
    std::span<const float> mask,
    double clip_eps_low = 0.2,
    double clip_eps_high = 0.2
) {
    if (new_logp.size() != old_logp.size() || new_logp.size() != advantages.size() ||
        new_logp.size() != mask.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "cispo_loss_masked length mismatch");
    }
    PolicyLossResult res{};
    res.log_prob_grads.resize(new_logp.size(), 0.0f);
    const SynopStatus st = synop_rl_cispo_loss_masked(
        new_logp.data(),
        old_logp.data(),
        advantages.data(),
        mask.data(),
        new_logp.size(),
        clip_eps_low,
        clip_eps_high,
        res.log_prob_grads.data(),
        &res.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

[[nodiscard]] inline Expected<PolicyLossResult> gspo_loss_masked(
    std::span<const float> new_logp,
    std::span<const float> old_logp,
    std::span<const float> advantages,
    std::span<const float> mask,
    std::span<const size_t> seq_lens,
    double clip_eps = 0.2
) {
    if (new_logp.size() != old_logp.size() || new_logp.size() != advantages.size() ||
        new_logp.size() != mask.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "gspo_loss_masked length mismatch");
    }
    size_t expected_total = 0;
    for (size_t sl : seq_lens) {
        if (sl > static_cast<size_t>(-1) - expected_total) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "gspo_loss_masked seq_lens overflow");
        }
        expected_total += sl;
    }
    if (expected_total != new_logp.size()) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "gspo_loss_masked sum(seq_lens) != logp length"
        );
    }
    PolicyLossResult res{};
    res.log_prob_grads.resize(new_logp.size(), 0.0f);
    const SynopStatus st = synop_rl_gspo_loss_masked(
        new_logp.data(),
        old_logp.data(),
        advantages.data(),
        mask.data(),
        seq_lens.data(),
        seq_lens.size(),
        clip_eps,
        res.log_prob_grads.data(),
        &res.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return res;
}

// ============================================================================
// 12. Model-Agnostic Elastic Depth Distillation
// ============================================================================

[[nodiscard]] inline Expected<DepthDistillationStepOutput> depth_distillation_step(
    std::span<const double> student_logits,
    std::span<const double> teacher_logits,
    uint32_t student_depth,
    uint32_t teacher_depth,
    uint32_t max_loops = 4,
    double temperature = 1.0,
    DepthDistillationMode mode = DepthDistillationMode::Ladder,
    DepthDistillationDivergence divergence = DepthDistillationDivergence::ForwardKl,
    double kl_weight = 1.0,
    double ce_weight = 0.0,
    double anchor_kl_weight = 0.0,
    std::span<const double> anchor_logits = {},
    std::optional<size_t> target_token = std::nullopt
) {
    if (student_logits.size() != teacher_logits.size()) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "teacher_logits length must match student_logits length"
        );
    }
    const double* anchor_ptr = nullptr;
    if (!anchor_logits.empty()) {
        if (anchor_logits.size() != student_logits.size()) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "anchor_logits length must match student_logits length"
            );
        }
        anchor_ptr = anchor_logits.data();
    }
    int64_t target_i64 = -1;
    if (target_token.has_value()) {
        if (target_token.value() > static_cast<size_t>((std::numeric_limits<int64_t>::max)())) {
            return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "target_token exceeds INT64_MAX");
        }
        target_i64 = static_cast<int64_t>(target_token.value());
    }
    DepthDistillationStepOutput out{};
    out.d_student_logits.resize(student_logits.size(), 0.0);
    const SynopStatus st = synop_distill_depth_step(
        student_logits.data(),
        teacher_logits.data(),
        anchor_ptr,
        student_logits.size(),
        target_i64,
        student_depth,
        teacher_depth,
        max_loops,
        temperature,
        static_cast<uint32_t>(mode),
        static_cast<uint32_t>(divergence),
        kl_weight,
        ce_weight,
        anchor_kl_weight,
        out.d_student_logits.data(),
        &out.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

// ============================================================================
// 13. Multimodal & Physical AI Distillation / RL Primitives
//     (MeanFlow, Shortcut/SCFM, GRPO-Guard, Negative-WER, ReinFlow, FQL)
// ============================================================================

[[nodiscard]] inline SynopGrpoGuardConfig default_grpo_guard_config() noexcept {
    return SynopGrpoGuardConfig{0.2, 1e-8, 0.2, 0.28, 0u, 0u, {0, 0, 0, 0, 0, 0}};
}

[[nodiscard]] inline SynopReinFlowConfig default_reinflow_config() noexcept {
    return SynopReinFlowConfig{
        0.2, 0.2, 0.01, 0.02, -10.0, 2.0, SYNOP_RL_KL_K3, 0u, {0, 0, 0}
    };
}

[[nodiscard]] inline SynopFqlConfig default_fql_config() noexcept {
    return SynopFqlConfig{0.99, 10.0, 1.0, 1.0, 1.0};
}

[[nodiscard]] inline Expected<MeanFlowStepOutput> mean_flow_step(
    std::span<const double> u_pred,
    std::span<const double> v_t,
    std::span<const double> jvp_du_dt,
    double r,
    double t,
    double adaptive_p = 1.0,
    double adaptive_c = 1e-3,
    std::optional<double> jvp_clip_norm = std::nullopt
) {
    if (u_pred.size() != v_t.size() || u_pred.size() != jvp_du_dt.size()) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "mean_flow_step length mismatch");
    }
    MeanFlowStepOutput out{};
    out.u_target.resize(u_pred.size(), 0.0);
    out.d_u_pred.resize(u_pred.size(), 0.0);
    const SynopStatus st = synop_mean_flow_step(
        u_pred.data(),
        v_t.data(),
        jvp_du_dt.data(),
        u_pred.size(),
        r,
        t,
        adaptive_p,
        adaptive_c,
        static_cast<uint8_t>(jvp_clip_norm.has_value() ? 1u : 0u),
        jvp_clip_norm.has_value() ? *jvp_clip_norm : 0.0,
        out.u_target.data(),
        out.d_u_pred.data(),
        &out.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<ShortcutScfmStepOutput> shortcut_scfm_step(
    std::span<const double> s_2d,
    std::span<const double> s_1,
    std::span<const double> s_2,
    double t,
    double step_size_d,
    double sc_weight = 1.0,
    double fm_weight = 0.25,
    double cumulative_weight = 0.1,
    std::span<const double> fm_s_base = {},
    std::span<const double> fm_v_true = {},
    std::span<const double> cumulative_target = {}
) {
    const size_t dim = s_2d.size();
    if (s_1.size() != dim || s_2.size() != dim) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "shortcut_scfm_step velocity length mismatch");
    }
    const bool has_fm = !fm_s_base.empty() || !fm_v_true.empty();
    if (has_fm && (fm_s_base.size() != dim || fm_v_true.size() != dim)) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "shortcut_scfm_step fm_anchor length mismatch");
    }
    const double* cum_ptr = nullptr;
    if (!cumulative_target.empty()) {
        if (cumulative_target.size() != dim) {
            return ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG, "shortcut_scfm_step cumulative_target length mismatch"
            );
        }
        cum_ptr = cumulative_target.data();
    }
    ShortcutScfmStepOutput out{};
    out.s_target.resize(dim, 0.0);
    out.d_s_2d.resize(dim, 0.0);
    double* d_base_ptr = nullptr;
    if (has_fm) {
        out.d_s_base.emplace(dim, 0.0);
        d_base_ptr = out.d_s_base->data();
    }
    const SynopStatus st = synop_shortcut_scfm_step(
        s_2d.data(),
        s_1.data(),
        s_2.data(),
        dim,
        t,
        step_size_d,
        has_fm ? fm_s_base.data() : nullptr,
        has_fm ? fm_v_true.data() : nullptr,
        cum_ptr,
        sc_weight,
        fm_weight,
        cumulative_weight,
        out.s_target.data(),
        out.d_s_2d.data(),
        d_base_ptr,
        &out.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<GrpoGuardRatioOutput> grpo_guard_regulated_ratio(
    std::span<const double> group_log_ratios,
    const SynopGrpoGuardConfig& cfg = default_grpo_guard_config()
) {
    GrpoGuardRatioOutput out{};
    out.normalized_log_ratios.resize(group_log_ratios.size(), 0.0);
    out.unclipped_ratios.resize(group_log_ratios.size(), 0.0);
    out.regulated_ratios.resize(group_log_ratios.size(), 0.0);
    const SynopStatus st = synop_grpo_guard_regulated_ratio(
        group_log_ratios.data(),
        group_log_ratios.size(),
        &cfg,
        out.normalized_log_ratios.data(),
        out.unclipped_ratios.data(),
        out.regulated_ratios.data(),
        &out.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<double> negative_wer_reward(
    std::span<const char* const> reference_words,
    std::span<const char* const> hypothesis_words
) noexcept {
    double reward = 0.0;
    const SynopStatus st = synop_negative_wer_reward(
        reference_words.empty() ? nullptr : reference_words.data(),
        reference_words.size(),
        hypothesis_words.empty() ? nullptr : hypothesis_words.data(),
        hypothesis_words.size(),
        &reward
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return reward;
}

[[nodiscard]] inline Expected<ReinFlowStepOutput> reinflow_step_loss(
    std::span<const double> mu_flat,
    std::span<const double> log_sigma_flat,
    std::span<const double> next_actions_flat,
    size_t num_steps,
    size_t action_dim,
    double old_log_prob,
    double advantage,
    std::optional<double> ref_log_prob = std::nullopt,
    const SynopReinFlowConfig& cfg = default_reinflow_config()
) {
    if (num_steps == 0 || action_dim == 0) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG,
            "reinflow_step_loss requires num_steps > 0 and action_dim > 0"
        );
    }
    if (num_steps > static_cast<size_t>(-1) / action_dim) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "reinflow_step_loss size overflow");
    }
    const size_t total = num_steps * action_dim;
    if (mu_flat.size() != total || log_sigma_flat.size() != total ||
        next_actions_flat.size() != total) {
        return ErrorInfo::make(
            SYNOP_ERR_INVALID_ARG, "reinflow_step_loss flat slice length mismatch"
        );
    }
    ReinFlowStepOutput out{};
    out.per_step_log_probs.resize(num_steps, 0.0);
    out.d_mu_flat.resize(total, 0.0);
    out.d_log_sigma_flat.resize(total, 0.0);
    const SynopStatus st = synop_reinflow_step_loss(
        mu_flat.data(),
        log_sigma_flat.data(),
        next_actions_flat.data(),
        num_steps,
        action_dim,
        old_log_prob,
        advantage,
        static_cast<uint8_t>(ref_log_prob.has_value() ? 1u : 0u),
        ref_log_prob.has_value() ? *ref_log_prob : 0.0,
        &cfg,
        out.per_step_log_probs.data(),
        out.d_mu_flat.data(),
        out.d_log_sigma_flat.data(),
        &out.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

[[nodiscard]] inline Expected<FqlStepOutput> fql_step(
    std::span<const double> v_pred,
    std::span<const double> a0_noise,
    std::span<const double> a1_data,
    std::span<const double> a_1step,
    std::span<const double> a_flow_sg,
    std::span<const double> d_q_da,
    double q_pred,
    double reward,
    bool done,
    double next_target_q,
    double q_1step,
    const SynopFqlConfig& cfg = default_fql_config()
) {
    const size_t dim = v_pred.size();
    if (a0_noise.size() != dim || a1_data.size() != dim || a_1step.size() != dim ||
        a_flow_sg.size() != dim || d_q_da.size() != dim) {
        return ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "fql_step action slice length mismatch");
    }
    FqlStepOutput out{};
    out.d_v_pred.resize(dim, 0.0);
    out.d_a_1step.resize(dim, 0.0);
    const SynopStatus st = synop_fql_step(
        v_pred.data(),
        a0_noise.data(),
        a1_data.data(),
        a_1step.data(),
        a_flow_sg.data(),
        d_q_da.data(),
        dim,
        q_pred,
        reward,
        static_cast<uint8_t>(done ? 1u : 0u),
        next_target_q,
        q_1step,
        &cfg,
        out.d_v_pred.data(),
        out.d_a_1step.data(),
        &out.summary
    );
    if (st != SYNOP_OK) {
        return ErrorInfo::from_last_error(st);
    }
    return out;
}

} // namespace synop::rl

#endif // SYNOP_RL_HPP_
