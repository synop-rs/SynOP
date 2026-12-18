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
 * RAII wrapper over {@code SynopServeRecSysHookHandle}.
 */
public final class RecSysHook implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private RecSysHook(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<RecSysHook> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_RECSYS_HOOK_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new RecSysHook(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_RECSYS_HOOK_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Boolean> isCpu() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outIsCpu = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeServe.SYNOP_SERVE_RECSYS_HOOK_IS_CPU.invokeExact(
                    handle.get(), outIsCpu);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outIsCpu.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
