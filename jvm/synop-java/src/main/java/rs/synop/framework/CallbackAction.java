package rs.synop.framework;

import rs.synop.nativeabi.NativeFramework;

/**
 * Callback control action returned by {@link CallbackChain} event emissions.
 */
public enum CallbackAction {
    CONTINUE(NativeFramework.CALLBACK_ACTION_CONTINUE),
    STOP(NativeFramework.CALLBACK_ACTION_STOP);

    private final int code;

    CallbackAction(int code) {
        this.code = code;
    }

    public int code() {
        return code;
    }

    public static CallbackAction fromCode(int code) {
        return switch (code) {
            case NativeFramework.CALLBACK_ACTION_CONTINUE -> CONTINUE;
            case NativeFramework.CALLBACK_ACTION_STOP -> STOP;
            default -> throw new IllegalArgumentException("Unknown CallbackAction code: " + code);
        };
    }
}
