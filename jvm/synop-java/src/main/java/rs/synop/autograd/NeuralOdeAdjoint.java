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
 * RAII wrapper over {@code SynopNeuralOdeAdjointHandle} (RK4 Neural ODE integrator and
 * O(1)-memory augmented adjoint backward pass bridged via Panama {@code Linker.upcallStub}).
 */
public final class NeuralOdeAdjoint implements AutoCloseable {
    /** ODE vector field {@code dz/dt = f(z, t)} bridged to {@code SynopOdeDynamicsFn}. */
    @FunctionalInterface
    public interface OdeDynamicsFn {
        /** Computes {@code dz/dt}. The returned {@link Tensor} is consumed by the bridge. */
        Tensor evaluate(Tensor z, float t);
    }

    /** Adjoint VJP callback {@code (z, az, t) -> vjp} bridged to {@code SynopOdeVjpFn}. */
    @FunctionalInterface
    public interface OdeVjpFn {
        /** Computes the VJP. The returned {@link Tensor} is consumed by the bridge. */
        Tensor evaluate(Tensor z, Tensor az, float t);
    }

    public record OdeAdjointResult(Tensor z0Reconstructed, Tensor gradZ0, Tensor gradTheta)
            implements AutoCloseable {
        @Override
        public void close() {
            if (z0Reconstructed != null) {
                z0Reconstructed.close();
            }
            if (gradZ0 != null) {
                gradZ0.close();
            }
            if (gradTheta != null) {
                gradTheta.close();
            }
        }
    }

    private static final MethodHandle DYNAMICS_UPCALL_TARGET = resolveDynamicsUpcallTarget();
    private static final MethodHandle VJP_UPCALL_TARGET = resolveVjpUpcallTarget();

    private final AtomicReference<MemorySegment> handle;

    private NeuralOdeAdjoint(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    private static MethodHandle resolveDynamicsUpcallTarget() {
        try {
            return MethodHandles.lookup().findStatic(
                    NeuralOdeAdjoint.class,
                    "dynamicsUpcallTrampoline",
                    MethodType.methodType(
                            int.class,
                            OdeDynamicsFn.class,
                            AtomicReference.class,
                            MemorySegment.class,
                            float.class,
                            MemorySegment.class,
                            MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    private static MethodHandle resolveVjpUpcallTarget() {
        try {
            return MethodHandles.lookup().findStatic(
                    NeuralOdeAdjoint.class,
                    "vjpUpcallTrampoline",
                    MethodType.methodType(
                            int.class,
                            OdeVjpFn.class,
                            AtomicReference.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            float.class,
                            MemorySegment.class,
                            MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    @SuppressWarnings("restricted")
    private static int dynamicsUpcallTrampoline(
            OdeDynamicsFn fn,
            AtomicReference<Throwable> errorSlot,
            MemorySegment zPtr,
            float t,
            MemorySegment userData,
            MemorySegment outDzPtr) {
        try (Tensor zClone = TensorBridge.wrap(TensorBridge.cloneRaw(zPtr))) {
            Tensor dz = fn.evaluate(zClone, t);
            if (dz == null || !dz.isValid()) {
                return SynopStatus.ERR_NULL_POINTER.code();
            }
            MemorySegment ownedOut = TensorBridge.cloneRaw(dz.rawHandle());
            if (dz != zClone) {
                dz.close();
            }
            outDzPtr.reinterpret(ValueLayout.ADDRESS.byteSize())
                    .set(ValueLayout.ADDRESS, 0L, ownedOut);
            return SynopStatus.OK.code();
        } catch (SynopException se) {
            errorSlot.compareAndSet(null, se);
            return se.error().status().code();
        } catch (Throwable err) {
            errorSlot.compareAndSet(null, err);
            return SynopStatus.ERR_INVALID_ARG.code();
        }
    }

    @SuppressWarnings("restricted")
    private static int vjpUpcallTrampoline(
            OdeVjpFn fn,
            AtomicReference<Throwable> errorSlot,
            MemorySegment zPtr,
            MemorySegment azPtr,
            float t,
            MemorySegment userData,
            MemorySegment outVjpPtr) {
        try (Tensor zClone = TensorBridge.wrap(TensorBridge.cloneRaw(zPtr));
                Tensor azClone = TensorBridge.wrap(TensorBridge.cloneRaw(azPtr))) {
            Tensor vjp = fn.evaluate(zClone, azClone, t);
            if (vjp == null || !vjp.isValid()) {
                return SynopStatus.ERR_NULL_POINTER.code();
            }
            MemorySegment ownedOut = TensorBridge.cloneRaw(vjp.rawHandle());
            if (vjp != zClone && vjp != azClone) {
                vjp.close();
            }
            outVjpPtr.reinterpret(ValueLayout.ADDRESS.byteSize())
                    .set(ValueLayout.ADDRESS, 0L, ownedOut);
            return SynopStatus.OK.code();
        } catch (SynopException se) {
            errorSlot.compareAndSet(null, se);
            return se.error().status().code();
        } catch (Throwable err) {
            errorSlot.compareAndSet(null, err);
            return SynopStatus.ERR_INVALID_ARG.code();
        }
    }

    public static SynopResult<NeuralOdeAdjoint> create(long numSteps) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_ODE_ADJOINT_NEW.invokeExact(numSteps, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new NeuralOdeAdjoint(out.get(ValueLayout.ADDRESS, 0L)));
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
                NativeAutograd.SYNOP_AUTOGRAD_ODE_ADJOINT_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> numSteps() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_ODE_ADJOINT_NUM_STEPS.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Integrates {@code dz/dt = f(z, t)} from {@code t0} to {@code t1} via RK4. */
    @SuppressWarnings("restricted")
    public SynopResult<Tensor> integrateRk4(Tensor z0, float t0, float t1, OdeDynamicsFn fFn) {
        Objects.requireNonNull(fFn, "fFn");
        try (Arena arena = Arena.ofConfined()) {
            AtomicReference<Throwable> errorSlot = new AtomicReference<>();
            MethodHandle bound = MethodHandles.insertArguments(DYNAMICS_UPCALL_TARGET, 0, fFn, errorSlot);
            MemorySegment fStub = SynopNativeLib.linker().upcallStub(
                    bound, NativeAutograd.ODE_DYNAMICS_FN_DESC, arena);
            MemorySegment outZ1 = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_ODE_INTEGRATE_RK4.invokeExact(
                    rawHandle(), TensorBridge.unwrap(z0), t0, t1, fStub, MemorySegment.NULL, outZ1);
            if (status != SynopStatus.OK.code()) {
                Throwable cbErr = errorSlot.get();
                if (cbErr != null) {
                    return SynopResult.err(
                            SynopStatus.fromCode(status),
                            cbErr.getMessage() == null ? cbErr.toString() : cbErr.getMessage());
                }
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outZ1.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Executes O(1)-memory backward augmented adjoint ODE integration ({@code t1 -> t0}). */
    @SuppressWarnings("restricted")
    public SynopResult<OdeAdjointResult> backwardAdjoint(
            Tensor z1,
            Tensor dlDz1,
            long[] thetaDims,
            float t0,
            float t1,
            OdeDynamicsFn fFn,
            OdeVjpFn vjpZFn,
            OdeVjpFn vjpThetaFn) {
        Objects.requireNonNull(fFn, "fFn");
        Objects.requireNonNull(vjpZFn, "vjpZFn");
        Objects.requireNonNull(vjpThetaFn, "vjpThetaFn");
        try (Arena arena = Arena.ofConfined()) {
            AtomicReference<Throwable> errorSlot = new AtomicReference<>();
            MemorySegment fStub = SynopNativeLib.linker().upcallStub(
                    MethodHandles.insertArguments(DYNAMICS_UPCALL_TARGET, 0, fFn, errorSlot),
                    NativeAutograd.ODE_DYNAMICS_FN_DESC,
                    arena);
            MemorySegment vjpZStub = SynopNativeLib.linker().upcallStub(
                    MethodHandles.insertArguments(VJP_UPCALL_TARGET, 0, vjpZFn, errorSlot),
                    NativeAutograd.ODE_VJP_FN_DESC,
                    arena);
            MemorySegment vjpThetaStub = SynopNativeLib.linker().upcallStub(
                    MethodHandles.insertArguments(VJP_UPCALL_TARGET, 0, vjpThetaFn, errorSlot),
                    NativeAutograd.ODE_VJP_FN_DESC,
                    arena);
            long rank = thetaDims == null ? 0L : thetaDims.length;
            MemorySegment dimsSeg = rank == 0L
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, thetaDims);
            MemorySegment outZ0Rec = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outGradZ0 = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outGradTheta = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_ODE_BACKWARD_ADJOINT.invokeExact(
                    rawHandle(),
                    TensorBridge.unwrap(z1),
                    TensorBridge.unwrap(dlDz1),
                    dimsSeg,
                    rank,
                    t0,
                    t1,
                    fStub,
                    vjpZStub,
                    vjpThetaStub,
                    MemorySegment.NULL,
                    outZ0Rec,
                    outGradZ0,
                    outGradTheta);
            if (status != SynopStatus.OK.code()) {
                Throwable cbErr = errorSlot.get();
                if (cbErr != null) {
                    return SynopResult.err(
                            SynopStatus.fromCode(status),
                            cbErr.getMessage() == null ? cbErr.toString() : cbErr.getMessage());
                }
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new OdeAdjointResult(
                    TensorBridge.wrap(outZ0Rec.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outGradZ0.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outGradTheta.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
