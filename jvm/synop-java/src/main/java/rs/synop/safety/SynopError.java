package rs.synop.safety;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Objects;
import rs.synop.nativeabi.NativeCore;

/**
 * Structured error returned across the C99 PanicFirewall boundary.
 */
public record SynopError(SynopStatus status, String message) {
    public SynopError {
        Objects.requireNonNull(status, "status");
        Objects.requireNonNull(message, "message");
    }

    /**
     * Captures the current thread-local PanicFirewall UTF-8 message for {@code rawStatus}.
     */
    public static SynopError fromNativeStatus(int rawStatus) {
        SynopStatus st = SynopStatus.fromCode(rawStatus);
        String msg = readLastErrorMessage();
        return new SynopError(st, msg);
    }

    /**
     * Reads the current thread-local PanicFirewall status code and message.
     */
    public static SynopError fromThreadLocal() {
        try {
            int code = (int) NativeCore.SYNOP_LAST_ERROR_CODE.invokeExact();
            String msg = readLastErrorMessage();
            return new SynopError(SynopStatus.fromCode(code), msg);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static String readLastErrorMessage() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment ptr = (MemorySegment) NativeCore.SYNOP_LAST_ERROR_UTF8.invokeExact(outLen);
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            return NativeCore.readUtf8Bytes(ptr, len);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
