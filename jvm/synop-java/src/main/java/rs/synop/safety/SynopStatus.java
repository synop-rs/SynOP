package rs.synop.safety;

/**
 * Fixed-width C99 ABI status codes mirroring {@code SynopStatus} in {@code synop_c.h}.
 */
public enum SynopStatus {
    OK(0),
    ERR_NULL_POINTER(1),
    ERR_INVALID_ARG(2),
    ERR_NON_FINITE(3),
    ERR_OUT_OF_DOMAIN(4),
    ERR_COMPUTE(5),
    ERR_RL(6),
    ERR_PANIC(255);

    private final int code;

    SynopStatus(int code) {
        this.code = code;
    }

    public int code() {
        return code;
    }

    public boolean isOk() {
        return this == OK;
    }

    public static SynopStatus fromCode(int code) {
        return switch (code) {
            case 0 -> OK;
            case 1 -> ERR_NULL_POINTER;
            case 2 -> ERR_INVALID_ARG;
            case 3 -> ERR_NON_FINITE;
            case 4 -> ERR_OUT_OF_DOMAIN;
            case 5 -> ERR_COMPUTE;
            case 6 -> ERR_RL;
            case 255 -> ERR_PANIC;
            default -> throw new IllegalArgumentException("Unknown SynopStatus code: " + code);
        };
    }
}
