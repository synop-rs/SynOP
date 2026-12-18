package rs.synop.framework;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeFramework;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopGradAccumHandle}.
 */
public final class GradAccumController implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GradAccumController(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GradAccumController> create(long accumSteps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_GRAD_ACCUM_NEW.invokeExact(
                    accumSteps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GradAccumController(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeFramework.SYNOP_FRAMEWORK_GRAD_ACCUM_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Boolean> recordMicroStep() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_GRAD_ACCUM_RECORD_MICRO_STEP
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> optimizerStep() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_GRAD_ACCUM_OPTIMIZER_STEP
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Float> scale() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeFramework.SYNOP_FRAMEWORK_GRAD_ACCUM_SCALE
                    .invokeExact(handle.get(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
