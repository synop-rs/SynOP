package rs.synop.serve;

import rs.synop.nativeabi.NativeServe;

/**
 * Recurrent / elastic-depth KV-cache slot policy mirroring {@code SYNOP_SERVE_RECURRENT_KV_*}.
 */
public enum RecurrentKvCacheMode {
    PER_LOOP(NativeServe.SYNOP_SERVE_RECURRENT_KV_PER_LOOP),
    LAST_LOOP(NativeServe.SYNOP_SERVE_RECURRENT_KV_LAST_LOOP);

    private final int code;

    RecurrentKvCacheMode(int code) {
        this.code = code;
    }

    public int code() {
        return code;
    }
}
