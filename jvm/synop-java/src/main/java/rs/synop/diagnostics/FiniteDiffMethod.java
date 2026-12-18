package rs.synop.diagnostics;

import rs.synop.nativeabi.NativeDiagnostics;

/**
 * Finite-difference stencil selector mirroring {@code SYNOP_FD_*} in {@code synop_c_diagnostics.h}.
 */
public enum FiniteDiffMethod {
    FORWARD_1ST(NativeDiagnostics.SYNOP_FD_FORWARD_1ST),
    CENTRAL_2ND(NativeDiagnostics.SYNOP_FD_CENTRAL_2ND),
    RICHARDSON_4TH(NativeDiagnostics.SYNOP_FD_RICHARDSON_4TH);

    private final int tag;

    FiniteDiffMethod(int tag) {
        this.tag = tag;
    }

    public int tag() {
        return tag;
    }

    public static FiniteDiffMethod fromTag(int tag) {
        return switch (tag) {
            case NativeDiagnostics.SYNOP_FD_FORWARD_1ST -> FORWARD_1ST;
            case NativeDiagnostics.SYNOP_FD_CENTRAL_2ND -> CENTRAL_2ND;
            case NativeDiagnostics.SYNOP_FD_RICHARDSON_4TH -> RICHARDSON_4TH;
            default -> throw new IllegalArgumentException("Unknown FiniteDiffMethod tag: " + tag);
        };
    }
}
