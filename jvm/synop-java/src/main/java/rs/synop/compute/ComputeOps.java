package rs.synop.compute;

import rs.synop.nativeabi.NativeCompute;

/**
 * Strongly typed dispatch enums matching the C99 tag constants in {@code synop_c_compute.h}.
 */
public final class ComputeOps {
    private ComputeOps() {}

    public enum BinaryOp {
        ADD(NativeCompute.SYNOP_BINARY_ADD),
        SUB(NativeCompute.SYNOP_BINARY_SUB),
        MUL(NativeCompute.SYNOP_BINARY_MUL),
        DIV(NativeCompute.SYNOP_BINARY_DIV),
        MAX(NativeCompute.SYNOP_BINARY_MAX),
        MIN(NativeCompute.SYNOP_BINARY_MIN);

        private final int code;

        BinaryOp(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum CmpOp {
        EQ(NativeCompute.SYNOP_CMP_EQ),
        NE(NativeCompute.SYNOP_CMP_NE),
        LT(NativeCompute.SYNOP_CMP_LT),
        LE(NativeCompute.SYNOP_CMP_LE),
        GT(NativeCompute.SYNOP_CMP_GT),
        GE(NativeCompute.SYNOP_CMP_GE);

        private final int code;

        CmpOp(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum UnaryMathOp {
        EXP(NativeCompute.SYNOP_UNARY_EXP),
        LOG(NativeCompute.SYNOP_UNARY_LOG),
        SQRT(NativeCompute.SYNOP_UNARY_SQRT),
        RSQRT(NativeCompute.SYNOP_UNARY_RSQRT),
        ABS(NativeCompute.SYNOP_UNARY_ABS),
        NEG(NativeCompute.SYNOP_UNARY_NEG),
        SIN(NativeCompute.SYNOP_UNARY_SIN),
        COS(NativeCompute.SYNOP_UNARY_COS),
        POW_SCALAR(NativeCompute.SYNOP_UNARY_POW_SCALAR),
        CLAMP(NativeCompute.SYNOP_UNARY_CLAMP);

        private final int code;

        UnaryMathOp(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum ActivationOp {
        RELU(NativeCompute.SYNOP_ACT_RELU),
        GELU(NativeCompute.SYNOP_ACT_GELU),
        SILU(NativeCompute.SYNOP_ACT_SILU),
        SIGMOID(NativeCompute.SYNOP_ACT_SIGMOID),
        TANH(NativeCompute.SYNOP_ACT_TANH),
        GELU_EXACT(NativeCompute.SYNOP_ACT_GELU_EXACT),
        LEAKY_RELU(NativeCompute.SYNOP_ACT_LEAKY_RELU),
        ELU(NativeCompute.SYNOP_ACT_ELU),
        SELU(NativeCompute.SYNOP_ACT_SELU),
        CELU(NativeCompute.SYNOP_ACT_CELU),
        RELU6(NativeCompute.SYNOP_ACT_RELU6),
        HARDSWISH(NativeCompute.SYNOP_ACT_HARDSWISH),
        HARDSIGMOID(NativeCompute.SYNOP_ACT_HARDSIGMOID),
        HARDTANH(NativeCompute.SYNOP_ACT_HARDTANH),
        MISH(NativeCompute.SYNOP_ACT_MISH),
        SOFTPLUS(NativeCompute.SYNOP_ACT_SOFTPLUS),
        SOFTSIGN(NativeCompute.SYNOP_ACT_SOFTSIGN),
        LOG_SIGMOID(NativeCompute.SYNOP_ACT_LOG_SIGMOID);

        private final int code;

        ActivationOp(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum InterpolateMode {
        NEAREST(NativeCompute.SYNOP_INTERP_NEAREST),
        BILINEAR(NativeCompute.SYNOP_INTERP_BILINEAR);

        private final int code;

        InterpolateMode(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum PadMode {
        ZERO(NativeCompute.SYNOP_PAD_ZERO),
        REFLECTION(NativeCompute.SYNOP_PAD_REFLECTION),
        REPLICATION(NativeCompute.SYNOP_PAD_REPLICATION);

        private final int code;

        PadMode(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum LossReduction {
        MEAN(NativeCompute.SYNOP_LOSS_REDUCTION_MEAN),
        SUM(NativeCompute.SYNOP_LOSS_REDUCTION_SUM),
        NONE(NativeCompute.SYNOP_LOSS_REDUCTION_NONE);

        private final int code;

        LossReduction(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum LinearAttnMode {
        ADDITIVE(NativeCompute.SYNOP_LINEAR_ATTN_ADDITIVE),
        GATED_DELTA(NativeCompute.SYNOP_LINEAR_ATTN_GATED_DELTA);

        private final int code;

        LinearAttnMode(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum KvCacheMode {
        F32(NativeCompute.SYNOP_KV_CACHE_F32),
        INT8_PER_TOKEN(NativeCompute.SYNOP_KV_CACHE_INT8_PER_TOKEN),
        FP8_E4M3_PER_TOKEN(NativeCompute.SYNOP_KV_CACHE_FP8_E4M3_PER_TOKEN);

        private final int code;

        KvCacheMode(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }

    public enum GgufScheme {
        Q4_0(NativeCompute.SYNOP_GGUF_SCHEME_Q4_0),
        Q8_0(NativeCompute.SYNOP_GGUF_SCHEME_Q8_0),
        Q4_K(NativeCompute.SYNOP_GGUF_SCHEME_Q4_K),
        Q6_K(NativeCompute.SYNOP_GGUF_SCHEME_Q6_K);

        private final int code;

        GgufScheme(int code) {
            this.code = code;
        }

        public int code() {
            return code;
        }
    }
}
