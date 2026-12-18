package rs.synop.inspect;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeInspect;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopOnlineWelfordHandle} (streaming 4-moment Welford accumulator).
 */
public final class OnlineWelford implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private OnlineWelford(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<OnlineWelford> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeInspect.SYNOP_INSPECT_WELFORD_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OnlineWelford(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeInspect.SYNOP_INSPECT_WELFORD_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> updateF32(float[] values) {
        try (Arena arena = Arena.ofConfined()) {
            long len = values == null ? 0L : values.length;
            MemorySegment seg = len == 0L
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, values);
            int status = (int) NativeInspect.SYNOP_INSPECT_WELFORD_UPDATE_F32.invokeExact(
                    rawHandle(), seg, len);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> count() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeInspect.SYNOP_INSPECT_WELFORD_COUNT.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<Double> queryDouble(MethodHandle mh) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_DOUBLE);
            int status = (int) mh.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_DOUBLE, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Double> mean() {
        return queryDouble(NativeInspect.SYNOP_INSPECT_WELFORD_MEAN);
    }

    public SynopResult<Double> variance() {
        return queryDouble(NativeInspect.SYNOP_INSPECT_WELFORD_VARIANCE);
    }

    public SynopResult<Double> std() {
        return queryDouble(NativeInspect.SYNOP_INSPECT_WELFORD_STD);
    }

    public SynopResult<Double> l2Norm() {
        return queryDouble(NativeInspect.SYNOP_INSPECT_WELFORD_L2_NORM);
    }

    public SynopResult<Double> skewness() {
        return queryDouble(NativeInspect.SYNOP_INSPECT_WELFORD_SKEWNESS);
    }

    public SynopResult<Double> excessKurtosis() {
        return queryDouble(NativeInspect.SYNOP_INSPECT_WELFORD_EXCESS_KURTOSIS);
    }
}
