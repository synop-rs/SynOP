package rs.synop.model;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeModel;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * Physical AI / VLA action clamping safety bounds ({@code SynopModelActionSafetyBoundsHandle}).
 */
public final class ActionSafetyBounds implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ActionSafetyBounds(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<ActionSafetyBounds> create(
            float[] lower, float[] upper, boolean hasMaxAbsDelta, float maxAbsDelta) {
        try (Arena arena = Arena.ofConfined()) {
            float[] safeLo = lower == null ? new float[0] : lower;
            float[] safeHi = upper == null ? new float[0] : upper;
            MemorySegment loSeg = ModelTensorBridge.allocFloats(arena, safeLo);
            MemorySegment hiSeg = ModelTensorBridge.allocFloats(arena, safeHi);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_ACTION_SAFETY_BOUNDS_NEW.invokeExact(
                    loSeg,
                    hiSeg,
                    (long) Math.min(safeLo.length, safeHi.length),
                    hasMaxAbsDelta,
                    maxAbsDelta,
                    out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ActionSafetyBounds(out.get(ValueLayout.ADDRESS, 0L)));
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

    public SynopResult<Tensor> clamp(Tensor chunk, float[] prevAction) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment prevSeg = (prevAction == null || prevAction.length == 0)
                    ? MemorySegment.NULL
                    : ModelTensorBridge.allocFloats(arena, prevAction);
            long prevLen = prevAction == null ? 0L : prevAction.length;
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeModel.SYNOP_MODEL_ACTION_SAFETY_BOUNDS_CLAMP.invokeExact(
                    rawHandle(), ModelTensorBridge.unwrap(chunk), prevSeg, prevLen, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(ModelTensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeModel.SYNOP_MODEL_ACTION_SAFETY_BOUNDS_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }
}
