package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.autograd.OptimizerConfigs.LbfgsConfig;
import rs.synop.autograd.OptimizerConfigs.LbfgsStepResult;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.SynopNativeLib;
import rs.synop.safety.SynopException;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopLbfgsHandle} (quasi-Newton L-BFGS with Panama FFM upcall closures).
 */
public final class LbfgsOptimizer implements AutoCloseable {
    /** Java objective + gradient callback bridged to C99 {@code SynopLbfgsEvalFn}. */
    @FunctionalInterface
    public interface LbfgsEvalFn {
        /**
         * Evaluates objective loss at {@code x} and writes the gradient vector into {@code outGrad}.
         */
        double evaluate(double[] x, double[] outGrad);
    }

    private static final MethodHandle UPCALL_TARGET = resolveUpcallTarget();

    private final AtomicReference<MemorySegment> handle;

    private LbfgsOptimizer(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    private static MethodHandle resolveUpcallTarget() {
        try {
            return MethodHandles.lookup().findStatic(
                    LbfgsOptimizer.class,
                    "evalUpcallTrampoline",
                    MethodType.methodType(
                            int.class,
                            LbfgsEvalFn.class,
                            AtomicReference.class,
                            MemorySegment.class,
                            long.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    @SuppressWarnings("restricted")
    private static int evalUpcallTrampoline(
            LbfgsEvalFn evalFn,
            AtomicReference<Throwable> errorSlot,
            MemorySegment xPtr,
            long len,
            MemorySegment userData,
            MemorySegment outLossPtr,
            MemorySegment outGradPtr) {
        try {
            int n = Math.toIntExact(len);
            double[] xArr = n == 0
                    ? new double[0]
                    : xPtr.reinterpret((long) n * Double.BYTES).toArray(ValueLayout.JAVA_DOUBLE);
            double[] gradArr = new double[n];
            double loss = evalFn.evaluate(xArr, gradArr);
            outLossPtr.reinterpret(Double.BYTES).set(ValueLayout.JAVA_DOUBLE, 0L, loss);
            if (n > 0) {
                MemorySegment dstGrad = outGradPtr.reinterpret((long) n * Double.BYTES);
                MemorySegment.copy(gradArr, 0, dstGrad, ValueLayout.JAVA_DOUBLE, 0L, n);
            }
            return SynopStatus.OK.code();
        } catch (SynopException se) {
            errorSlot.compareAndSet(null, se);
            return se.error().status().code();
        } catch (Throwable t) {
            errorSlot.compareAndSet(null, t);
            return SynopStatus.ERR_INVALID_ARG.code();
        }
    }

    public static SynopResult<LbfgsOptimizer> create(LbfgsConfig cfg) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cfgSeg = cfg == null ? MemorySegment.NULL : cfg.toSegment(arena);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_LBFGS_NEW.invokeExact(cfgSeg, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new LbfgsOptimizer(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAutograd.SYNOP_AUTOGRAD_LBFGS_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Void> reset() {
        try {
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_LBFGS_RESET.invokeExact(rawHandle());
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(null);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Executes one L-BFGS line-search step mutating {@code x} in place using a Panama
     * {@link java.lang.foreign.Linker#upcallStub} bridge.
     */
    @SuppressWarnings("restricted")
    public SynopResult<LbfgsStepResult> stepClosure(double[] x, LbfgsEvalFn evalFn) {
        Objects.requireNonNull(evalFn, "evalFn");
        if (x == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "x must not be null");
        }
        try (Arena arena = Arena.ofConfined()) {
            AtomicReference<Throwable> errorSlot = new AtomicReference<>();
            MethodHandle bound = MethodHandles.insertArguments(UPCALL_TARGET, 0, evalFn, errorSlot);
            MemorySegment upcallStub = SynopNativeLib.linker().upcallStub(
                    bound, NativeAutograd.LBFGS_EVAL_FN_DESC, arena);
            MemorySegment xSeg = x.length == 0
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, x);
            MemorySegment outRes = arena.allocate(NativeAutograd.LBFGS_STEP_RESULT_LAYOUT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_LBFGS_STEP_CLOSURE.invokeExact(
                    rawHandle(), xSeg, (long) x.length, upcallStub, MemorySegment.NULL, outRes);
            if (status != SynopStatus.OK.code()) {
                Throwable cbErr = errorSlot.get();
                if (cbErr != null) {
                    return SynopResult.err(
                            SynopStatus.fromCode(status),
                            cbErr.getMessage() == null ? cbErr.toString() : cbErr.getMessage());
                }
                return SynopResult.fromNativeError(status);
            }
            if (x.length > 0) {
                MemorySegment.copy(xSeg, ValueLayout.JAVA_DOUBLE, 0L, x, 0, x.length);
            }
            double loss = (double) NativeAutograd.VH_LBFGS_RES_LOSS.get(outRes, 0L);
            double gradNorm = (double) NativeAutograd.VH_LBFGS_RES_GRAD_NORM.get(outRes, 0L);
            return SynopResult.ok(new LbfgsStepResult(loss, gradNorm));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
