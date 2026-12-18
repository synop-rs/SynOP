package rs.synop.serve;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeServe;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopServeRuntimeBundleHandle}.
 */
public final class RuntimeBundle implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private RuntimeBundle(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<RuntimeBundle> fromJson(String configJson, long seed) {
        return fromJson(configJson, seed, 8);
    }

    public static SynopResult<RuntimeBundle> fromJson(
            String configJson, long seed, int maxResidentAdapters) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment jsonSeg = configJson == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(configJson);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_RUNTIME_BUNDLE_FROM_JSON.invokeExact(
                    jsonSeg, seed, maxResidentAdapters, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RuntimeBundle(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    MemorySegment rawHandle() {
        return handle.get();
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeServe.SYNOP_SERVE_RUNTIME_BUNDLE_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
