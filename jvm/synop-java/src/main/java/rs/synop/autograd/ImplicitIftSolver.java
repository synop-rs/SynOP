package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.SynopNativeLib;
import rs.synop.safety.SynopException;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopImplicitIftSolverHandle} (Implicit Function Theorem fixed-point
 * solver and O(1)-memory GMRES implicit VJP).
 */
public final class ImplicitIftSolver implements AutoCloseable {
    /** Fixed-point contraction map {@code z -> g(z)} bridged via Panama {@code Linker.upcallStub}. */
    @FunctionalInterface
    public interface TensorUnaryFn {
        /** Computes {@code g(z)}. The returned {@link Tensor} is consumed by the callback bridge. */
        Tensor apply(Tensor z);
    }

    public record FixedPointInfo(double residual, int iterations) {}

    public record FixedPointResult(Tensor zStar, FixedPointInfo info) implements AutoCloseable {
        @Override
        public void close() {
            if (zStar != null) {
                zStar.close();
            }
        }
    }

    public record ImplicitVjpInfo(double residual, int gmresIters) {}

    public record ImplicitVjpResult(Tensor gradTheta, ImplicitVjpInfo info) implements AutoCloseable {
        @Override
        public void close() {
            if (gradTheta != null) {
                gradTheta.close();
            }
        }
    }

    private static final MethodHandle UNARY_UPCALL_TARGET = resolveUnaryUpcallTarget();

    private final AtomicReference<MemorySegment> handle;

    private ImplicitIftSolver(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    private static MethodHandle resolveUnaryUpcallTarget() {
        try {
            return MethodHandles.lookup().findStatic(
                    ImplicitIftSolver.class,
                    "tensorUnaryUpcallTrampoline",
                    MethodType.methodType(
                            int.class,
                            TensorUnaryFn.class,
                            AtomicReference.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    @SuppressWarnings("restricted")
    private static int tensorUnaryUpcallTrampoline(
            TensorUnaryFn fn,
            AtomicReference<Throwable> errorSlot,
            MemorySegment zPtr,
            MemorySegment userData,
            MemorySegment outTensorPtr) {
        try (Tensor zClone = TensorBridge.wrap(TensorBridge.cloneRaw(zPtr))) {
            Tensor result = fn.apply(zClone);
            if (result == null || !result.isValid()) {
                return SynopStatus.ERR_NULL_POINTER.code();
            }
            MemorySegment ownedOut = TensorBridge.cloneRaw(result.rawHandle());
            if (result != zClone) {
                result.close();
            }
            outTensorPtr.reinterpret(ValueLayout.ADDRESS.byteSize())
                    .set(ValueLayout.ADDRESS, 0L, ownedOut);
            return SynopStatus.OK.code();
        } catch (SynopException se) {
            errorSlot.compareAndSet(null, se);
            return se.error().status().code();
        } catch (Throwable t) {
            errorSlot.compareAndSet(null, t);
            return SynopStatus.ERR_INVALID_ARG.code();
        }
    }

    public static SynopResult<ImplicitIftSolver> create(long maxFwdIters, double fwdTol) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_IFT_SOLVER_NEW.invokeExact(
                    maxFwdIters, fwdTol, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ImplicitIftSolver(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAutograd.SYNOP_AUTOGRAD_IFT_SOLVER_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    /**
     * Solves the fixed-point equation {@code z* = g(z*)} using a Panama
     * {@link java.lang.foreign.Linker#upcallStub} callback bridge.
     */
    @SuppressWarnings("restricted")
    public SynopResult<FixedPointResult> solveFixedPoint(Tensor z0, TensorUnaryFn gFn) {
        Objects.requireNonNull(gFn, "gFn");
        try (Arena arena = Arena.ofConfined()) {
            AtomicReference<Throwable> errorSlot = new AtomicReference<>();
            MethodHandle bound = MethodHandles.insertArguments(UNARY_UPCALL_TARGET, 0, gFn, errorSlot);
            MemorySegment upcallStub = SynopNativeLib.linker().upcallStub(
                    bound, NativeAutograd.TENSOR_UNARY_FN_DESC, arena);
            MemorySegment outZStar = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outInfo = arena.allocate(NativeAutograd.FIXED_POINT_INFO_LAYOUT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_IFT_SOLVE_FIXED_POINT.invokeExact(
                    rawHandle(),
                    TensorBridge.unwrap(z0),
                    upcallStub,
                    MemorySegment.NULL,
                    outZStar,
                    outInfo);
            if (status != SynopStatus.OK.code()) {
                Throwable cbErr = errorSlot.get();
                if (cbErr != null) {
                    return SynopResult.err(
                            SynopStatus.fromCode(status),
                            cbErr.getMessage() == null ? cbErr.toString() : cbErr.getMessage());
                }
                return SynopResult.fromNativeError(status);
            }
            Tensor zStar = TensorBridge.wrap(outZStar.get(ValueLayout.ADDRESS, 0L));
            double residual = (double) NativeAutograd.VH_FP_RESIDUAL.get(outInfo, 0L);
            int iterations = (int) NativeAutograd.VH_FP_ITERATIONS.get(outInfo, 0L);
            return SynopResult.ok(new FixedPointResult(zStar, new FixedPointInfo(residual, iterations)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /**
     * Computes O(1)-memory implicit gradient {@code (I - J_z^T) w = dl_dz}, {@code grad_theta = J_theta^T w}.
     */
    public SynopResult<ImplicitVjpResult> implicitVjpLinear(
            Tensor zStar, Tensor dlDz, Tensor jacobianZT, Tensor jacobianThetaT) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outGradTheta = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outInfo = arena.allocate(NativeAutograd.IMPLICIT_VJP_INFO_LAYOUT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_IFT_IMPLICIT_VJP_LINEAR.invokeExact(
                    rawHandle(),
                    TensorBridge.unwrap(zStar),
                    TensorBridge.unwrap(dlDz),
                    TensorBridge.unwrap(jacobianZT),
                    TensorBridge.unwrap(jacobianThetaT),
                    outGradTheta,
                    outInfo);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            Tensor gradTheta = TensorBridge.wrap(outGradTheta.get(ValueLayout.ADDRESS, 0L));
            double residual = (double) NativeAutograd.VH_VJP_RESIDUAL.get(outInfo, 0L);
            int gmresIters = (int) NativeAutograd.VH_VJP_GMRES_ITERS.get(outInfo, 0L);
            return SynopResult.ok(
                    new ImplicitVjpResult(gradTheta, new ImplicitVjpInfo(residual, gmresIters)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
