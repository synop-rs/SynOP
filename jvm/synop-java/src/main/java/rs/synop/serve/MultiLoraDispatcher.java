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
 * RAII wrapper over {@code SynopServeMultiLoraDispatcherHandle}.
 */
public final class MultiLoraDispatcher implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private MultiLoraDispatcher(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<MultiLoraDispatcher> create(
            RuntimeBundle runtimeBundle,
            int maxActiveAdaptersPerBatch,
            TelemetrySidecar telemetry) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rbPtr = runtimeBundle == null
                    ? MemorySegment.NULL
                    : runtimeBundle.rawHandle();
            MemorySegment telePtr = telemetry == null
                    ? MemorySegment.NULL
                    : telemetry.rawHandle();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeServe.SYNOP_SERVE_MULTI_LORA_DISPATCHER_NEW.invokeExact(
                    rbPtr, maxActiveAdaptersPerBatch, telePtr, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new MultiLoraDispatcher(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeServe.SYNOP_SERVE_MULTI_LORA_DISPATCHER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> adapterCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeServe.SYNOP_SERVE_MULTI_LORA_ADAPTER_COUNT.invokeExact(
                    handle.get(), outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outCount.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
