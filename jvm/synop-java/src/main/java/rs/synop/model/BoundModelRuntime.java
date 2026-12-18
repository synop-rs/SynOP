package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Bound model runtime pairing a {@link BuiltArchitecture} with an {@link AdapterBank}
 * ({@code SynopModelBoundRuntimeHandle}).
 */
public final class BoundModelRuntime implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    BoundModelRuntime(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    public SynopResult<String> modelId() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment h = rawHandle();
            return ModelTensorBridge.readDynamicCString(
                    arena,
                    96L,
                    (buf, cap, outLen) -> (int) NativeModel.SYNOP_MODEL_BOUND_RUNTIME_MODEL_ID
                            .invokeExact(h, buf, cap, outLen));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> adapterCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeModel.SYNOP_MODEL_BOUND_RUNTIME_ADAPTER_COUNT
                    .invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_BOUND_RUNTIME_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
