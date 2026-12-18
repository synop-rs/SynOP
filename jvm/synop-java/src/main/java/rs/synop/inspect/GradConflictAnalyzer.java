package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.inspect.InspectTypes.GradConflictInfo;
import rs.synop.inspect.InspectTypes.GradStage;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopGradConflictAnalyzerHandle} (multi-task gradient conflict barrier).
 */
public final class GradConflictAnalyzer implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GradConflictAnalyzer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GradConflictAnalyzer> create(GradStage stage, double eps) {
        try (Arena arena = Arena.ofConfined()) {
            byte tag = stage == null ? GradStage.PRE_SYNC.tag() : stage.tag();
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_GRAD_CONFLICT_NEW.invokeExact(tag, eps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GradConflictAnalyzer(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeInspect.SYNOP_INSPECT_GRAD_CONFLICT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> submit(long taskId, int pathId, GradStage stage, Tensor grad) {
        try {
            byte tag = stage == null ? GradStage.PRE_SYNC.tag() : stage.tag();
            int status = (int) NativeInspect.SYNOP_INSPECT_GRAD_CONFLICT_SUBMIT.invokeExact(
                    rawHandle(), taskId, pathId, tag, TensorBridge.unwrap(grad));
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> finalizeTask(long taskId) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_GRAD_CONFLICT_FINALIZE_TASK.invokeExact(
                    rawHandle(), taskId, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outCount.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<GradConflictInfo[]> copyResults() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_GRAD_CONFLICT_COPY_RESULTS.invokeExact(
                    rawHandle(), MemorySegment.NULL, 0L, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int count = Math.toIntExact(outCount.get(ValueLayout.JAVA_LONG, 0L));
            if (count == 0) {
                return SynopResult.ok(new GradConflictInfo[0]);
            }
            MemorySegment arr = arena.allocate(NativeInspect.GRAD_CONFLICT_INFO_LAYOUT, count);
            status = (int) NativeInspect.SYNOP_INSPECT_GRAD_CONFLICT_COPY_RESULTS.invokeExact(
                    rawHandle(), arr, (long) count, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long stride = NativeInspect.GRAD_CONFLICT_INFO_LAYOUT.byteSize();
            GradConflictInfo[] items = new GradConflictInfo[count];
            for (int i = 0; i < count; i++) {
                MemorySegment elem = arr.asSlice((long) i * stride, stride);
                items[i] = new GradConflictInfo(
                        (double) NativeInspect.VH_GCONF_COSINE_SIM.get(elem, 0L),
                        (int) NativeInspect.VH_GCONF_LHS_PATH_ID.get(elem, 0L),
                        (int) NativeInspect.VH_GCONF_RHS_PATH_ID.get(elem, 0L),
                        ((byte) NativeInspect.VH_GCONF_IS_CONFLICTING.get(elem, 0L)) != 0);
            }
            return SynopResult.ok(items);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
