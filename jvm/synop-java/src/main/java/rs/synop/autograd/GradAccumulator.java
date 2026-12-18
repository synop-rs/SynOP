package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopGradAccumulatorHandle} (micro-batch gradient accumulator).
 */
public final class GradAccumulator implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GradAccumulator(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GradAccumulator> create() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_NEW.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GradAccumulator(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAutograd.SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> microSteps() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_MICRO_STEPS.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> tensorCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_TENSOR_COUNT.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> addMicroGrads(Tensor[] grads) {
        try (Arena arena = Arena.ofConfined()) {
            long count = grads == null ? 0L : grads.length;
            MemorySegment gArr = TensorBridge.allocateHandleArray(arena, grads);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_ADD_MICRO_GRADS.invokeExact(
                    rawHandle(), gArr, count);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor[]> finishMean() {
        SynopResult<Long> countRes = tensorCount();
        if (countRes.isErr()) {
            return SynopResult.err(countRes.error());
        }
        long expected = countRes.unwrap();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outCount = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outArr = expected == 0L
                    ? MemorySegment.NULL
                    : arena.allocate(ValueLayout.ADDRESS, expected);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_ACCUMULATOR_FINISH_MEAN.invokeExact(
                    rawHandle(), outArr, expected, outCount);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            int actual = Math.toIntExact(outCount.get(ValueLayout.JAVA_LONG, 0L));
            Tensor[] result = new Tensor[actual];
            for (int i = 0; i < actual; i++) {
                result[i] = TensorBridge.wrap(outArr.getAtIndex(ValueLayout.ADDRESS, i));
            }
            return SynopResult.ok(result);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
