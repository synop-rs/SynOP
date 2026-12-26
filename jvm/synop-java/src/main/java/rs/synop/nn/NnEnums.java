package rs.synop.nn;

import rs.synop.nativeabi.NativeNn;

/**
 * Strongly typed Java enums mirroring the C99 tag constants in {@code synop_c_nn.h}.
 */
public final class NnEnums {
    private NnEnums() {}

    public enum Activation {
        RELU(NativeNn.SYNOP_NN_ACT_RELU),
        GELU(NativeNn.SYNOP_NN_ACT_GELU),
        SILU(NativeNn.SYNOP_NN_ACT_SILU),
        SIGMOID(NativeNn.SYNOP_NN_ACT_SIGMOID),
        TANH(NativeNn.SYNOP_NN_ACT_TANH);

        private final int tag;

        Activation(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum UpsampleMode {
        NEAREST(NativeNn.SYNOP_NN_UPSAMPLE_NEAREST),
        BILINEAR(NativeNn.SYNOP_NN_UPSAMPLE_BILINEAR);

        private final int tag;

        UpsampleMode(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum PadMode {
        ZERO(NativeNn.SYNOP_NN_PAD_ZERO),
        REFLECTION(NativeNn.SYNOP_NN_PAD_REFLECTION),
        REPLICATION(NativeNn.SYNOP_NN_PAD_REPLICATION);

        private final int tag;

        PadMode(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum InjectionMode {
        NONE(NativeNn.SYNOP_NN_INJECT_NONE),
        ADDITIVE(NativeNn.SYNOP_NN_INJECT_ADDITIVE),
        GATED(NativeNn.SYNOP_NN_INJECT_GATED);

        private final int tag;

        InjectionMode(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum AffinityKind {
        SOFTMAX(NativeNn.SYNOP_NN_AFFINITY_SOFTMAX),
        SIGMOID(NativeNn.SYNOP_NN_AFFINITY_SIGMOID);

        private final int tag;

        AffinityKind(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum PredictionType {
        EPSILON(NativeNn.SYNOP_NN_PRED_EPSILON),
        SAMPLE(NativeNn.SYNOP_NN_PRED_SAMPLE),
        V_PREDICTION(NativeNn.SYNOP_NN_PRED_V_PREDICTION);

        private final int tag;

        PredictionType(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum VarianceType {
        FIXED_SMALL(NativeNn.SYNOP_NN_VAR_FIXED_SMALL),
        FIXED_LARGE(NativeNn.SYNOP_NN_VAR_FIXED_LARGE);

        private final int tag;

        VarianceType(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum ScatterReduceOp {
        SUM(NativeNn.SYNOP_NN_SCATTER_SUM),
        MEAN(NativeNn.SYNOP_NN_SCATTER_MEAN),
        MAX(NativeNn.SYNOP_NN_SCATTER_MAX);

        private final int tag;

        ScatterReduceOp(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum SurrogateKind {
        FAST_SIGMOID(NativeNn.SYNOP_NN_SURROGATE_FAST_SIGMOID),
        ATAN(NativeNn.SYNOP_NN_SURROGATE_ATAN),
        SUPER_SPIKE(NativeNn.SYNOP_NN_SURROGATE_SUPER_SPIKE),
        TRIANGULAR(NativeNn.SYNOP_NN_SURROGATE_TRIANGULAR);

        private final int tag;

        SurrogateKind(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum ResetMode {
        ZERO_HARD(NativeNn.SYNOP_NN_RESET_ZERO_HARD),
        SUBTRACT_SOFT(NativeNn.SYNOP_NN_RESET_SUBTRACT_SOFT);

        private final int tag;

        ResetMode(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum AelifPreset {
        ADAPTING(NativeNn.SYNOP_NN_AELIF_ADAPTING),
        BURSTING(NativeNn.SYNOP_NN_AELIF_BURSTING),
        TONIC(NativeNn.SYNOP_NN_AELIF_TONIC);

        private final int tag;

        AelifPreset(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum IzhikevichPreset {
        REGULAR_SPIKING(NativeNn.SYNOP_NN_IZHIKEVICH_REGULAR_SPIKING),
        FAST_SPIKING(NativeNn.SYNOP_NN_IZHIKEVICH_FAST_SPIKING),
        CHATTERING(NativeNn.SYNOP_NN_IZHIKEVICH_CHATTERING);

        private final int tag;

        IzhikevichPreset(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum ActionHeadMode {
        DIRECT_REGRESSION(NativeNn.SYNOP_NN_ACTION_DIRECT_REGRESSION),
        FLOW_VELOCITY(NativeNn.SYNOP_NN_ACTION_FLOW_VELOCITY);

        private final int tag;

        ActionHeadMode(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum SamplerKind {
        SEQUENTIAL(NativeNn.SYNOP_NN_SAMPLER_SEQUENTIAL),
        RANDOM(NativeNn.SYNOP_NN_SAMPLER_RANDOM),
        WEIGHTED(NativeNn.SYNOP_NN_SAMPLER_WEIGHTED);

        private final int tag;

        SamplerKind(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }

    public enum DLoopConfidenceMetric {
        SUM_LOG_PROB(NativeNn.SYNOP_NN_DLOOP_SUM_LOG_PROB),
        MEAN_LOG_PROB(NativeNn.SYNOP_NN_DLOOP_MEAN_LOG_PROB),
        PRODUCT_PROB(NativeNn.SYNOP_NN_DLOOP_PRODUCT_PROB);

        private final int tag;

        DLoopConfidenceMetric(int tag) {
            this.tag = tag;
        }

        public int tag() {
            return tag;
        }
    }
}
