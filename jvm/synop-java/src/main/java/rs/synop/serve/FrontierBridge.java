package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopServeFrontierBridgeHandle}.
 */
public final class FrontierBridge implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private FrontierBridge(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<FrontierBridge> newMtp(
            int dModel, int vocabSize, int numDepths, int verifyLen, long seed) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_FRONTIER_BRIDGE_NEW_MTP.invokeExact(
                    dModel, vocabSize, numDepths, verifyLen, seed, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new FrontierBridge(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_FRONTIER_BRIDGE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<String> strategy() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeServe.SYNOP_SERVE_FRONTIER_BRIDGE_STRATEGY.invokeExact(
                    handle.get(), MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok("");
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_BYTE, len + 1L);
            status = (int) NativeServe.SYNOP_SERVE_FRONTIER_BRIDGE_STRATEGY.invokeExact(
                    handle.get(), buf, len + 1L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            byte[] bytes = buf.asSlice(0L, len).toArray(ValueLayout.JAVA_BYTE);
            return SynopResult.ok(new String(bytes, StandardCharsets.UTF_8));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
