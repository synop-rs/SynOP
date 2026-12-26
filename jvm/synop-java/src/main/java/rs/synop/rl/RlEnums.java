package rs.synop.rl;

import rs.synop.nativeabi.NativeRl;

/**
 * Fixed-width enum tags mirroring {@code synop_c_rl.h}.
 */
public final class RlEnums {
    private RlEnums() {}

    public enum KlEstimator {
        K1(NativeRl.KL_K1),
        K2(NativeRl.KL_K2),
        K3(NativeRl.KL_K3);

        private final int code;

        KlEstimator(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum DpoLossKind {
        SIGMOID(NativeRl.DPO_SIGMOID),
        IPO(NativeRl.DPO_IPO),
        CDPO(NativeRl.DPO_CDPO),
        SIMPO(NativeRl.DPO_SIMPO);

        private final int code;

        DpoLossKind(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum OpdDivergenceKind {
        REVERSE_KL(NativeRl.OPD_REVERSE_KL),
        FORWARD_KL(NativeRl.OPD_FORWARD_KL),
        JSD(NativeRl.OPD_JSD),
        SKEW_KL(NativeRl.OPD_SKEW_KL);

        private final int code;

        OpdDivergenceKind(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum GrpoAdvantageKind {
        STANDARD(NativeRl.GRPO_ADV_STANDARD),
        DR_GRPO(NativeRl.GRPO_ADV_DR_GRPO),
        RLOO(NativeRl.GRPO_ADV_RLOO);

        private final int code;

        GrpoAdvantageKind(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum PreferenceAlgorithm {
        DPO_SIGMOID(NativeRl.PREF_ALGO_DPO_SIGMOID),
        DPO_IPO(NativeRl.PREF_ALGO_DPO_IPO),
        DPO_CDPO(NativeRl.PREF_ALGO_DPO_CDPO),
        DPO_SIMPO(NativeRl.PREF_ALGO_DPO_SIMPO),
        ORPO(NativeRl.PREF_ALGO_ORPO),
        KTO(NativeRl.PREF_ALGO_KTO);

        private final int code;

        PreferenceAlgorithm(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum ProperScoringRule {
        LOG(NativeRl.SCORING_LOG),
        BRIER(NativeRl.SCORING_BRIER),
        SPHERICAL(NativeRl.SCORING_SPHERICAL),
        HYBRID(NativeRl.SCORING_HYBRID);

        private final int code;

        ProperScoringRule(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum DepthDistillationMode {
        LADDER(NativeRl.DISTILL_MODE_LADDER),
        TOP_TEACHER(NativeRl.DISTILL_MODE_TOP_TEACHER);

        private final int code;

        DepthDistillationMode(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum DepthDistillationDivergence {
        FORWARD_KL(NativeRl.DISTILL_DIV_FORWARD_KL),
        REVERSE_KL(NativeRl.DISTILL_DIV_REVERSE_KL),
        JENSEN_SHANNON(NativeRl.DISTILL_DIV_JENSEN_SHANNON),
        SKEW_KL(NativeRl.DISTILL_DIV_SKEW_KL);

        private final int code;

        DepthDistillationDivergence(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }
}
