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
 * RAII wrapper over {@code SynopServeSpeculativeCoordHandle}.
 */
public final class SpeculativeCoordinator implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private SpeculativeCoordinator(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<SpeculativeCoordinator> create(
            RuntimeBundle runtimeBundle,
            KvCacheManager kvManager,
            short maxDraftTokens,
            int maxBatchCandidates,
            PagedStatePool statePool,
            TelemetrySidecar telemetry) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            MemorySegment kmPtr = kvManager == null
                    ? MemorySegment.NULL
                    : kvManager.rawHandle();
            MemorySegment spPtr = statePool == null
                    ? MemorySegment.NULL
                    : statePool.rawHandle();
            MemorySegment telePtr = telemetry == null
                    ? MemorySegment.NULL
                    : telemetry.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_SPECULATIVE_COORD_NEW.invokeExact(
                    rbPtr, kmPtr, maxDraftTokens, maxBatchCandidates, spPtr, telePtr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SpeculativeCoordinator(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_SPECULATIVE_COORD_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Boolean> isReady() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outReady = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeServe.SYNOP_SERVE_SPECULATIVE_COORD_IS_READY.invokeExact(
                    handle.get(), outReady);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outReady.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
