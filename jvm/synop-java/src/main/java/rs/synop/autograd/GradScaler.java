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
 * RAII wrapper over {@code SynopGradScalerHandle} (mixed-precision dynamic loss scaler).
 */
public final class GradScaler implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GradScaler(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GradScaler> create(
            float initScale, float growthFactor, float backoffFactor, long growthInterval) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_SCALER_NEW.invokeExact(
                    initScale, growthFactor, backoffFactor, growthInterval, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GradScaler(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAutograd.SYNOP_AUTOGRAD_GRAD_SCALER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Float> scale() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_SCALER_SCALE.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> skippedSteps() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_SCALER_SKIPPED_STEPS.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> scaleGradsInplace(Tensor[] grads) {
        try (Arena arena = Arena.ofConfined()) {
            long count = grads == null ? 0L : grads.length;
            MemorySegment gArr = TensorBridge.allocateHandleArray(arena, grads);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_SCALER_SCALE_GRADS_INPLACE.invokeExact(
                    rawHandle(), gArr, count);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Boolean> stepAndUpdate(Optimizer opt, Tensor[] params, Tensor[] grads) {
        if (params != null && grads != null && params.length != grads.length) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "params.length (" + params.length + ") != grads.length (" + grads.length + ")");
        }
        try (Arena arena = Arena.ofConfined()) {
            long count = params == null ? 0L : params.length;
            MemorySegment optPtr = opt == null ? MemorySegment.NULL : opt.rawHandle();
            MemorySegment pArr = TensorBridge.allocateHandleArray(arena, params);
            MemorySegment gArr = TensorBridge.allocateHandleArray(arena, grads);
            MemorySegment outApplied = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_GRAD_SCALER_STEP_AND_UPDATE.invokeExact(
                    rawHandle(), optPtr, pArr, gArr, count, outApplied);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outApplied.get(ValueLayout.JAVA_BOOLEAN, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
