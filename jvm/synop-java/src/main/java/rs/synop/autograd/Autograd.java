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
 * Top-level Layer 3a Autograd static facade providing gradient clipping/verification, higher-order
 * forward-mode AD ({@code jvp}, {@code kthDirectionalDerivative}, {@code pinnPdeDerivatives},
 * {@code hvp}, {@code hvpQuadratic}) via real Panama FFM {@code Linker.upcallStub} bridges,
 * and runtime capability catalog introspection.
 */
public final class Autograd {
    /** Forward-mode dual function {@code DualTensor -> DualTensor} bridged to {@code SynopDualFn}. */
    @FunctionalInterface
    public interface DualFn {
        /**
         * Evaluates the function on a borrowed {@link DualTensor} and returns an owned
         * {@link DualTensor} (whose ownership transfers to Rust).
         */
        DualTensor apply(DualTensor dual);
    }

    public record JvpResult(Tensor primal, Tensor tangent) implements AutoCloseable {
        @Override
        public void close() {
            if (primal != null) {
                primal.close();
            }
            if (tangent != null) {
                tangent.close();
            }
        }
    }

    public record PinnDerivativesResult(Tensor u, Tensor d1, Tensor d2) implements AutoCloseable {
        @Override
        public void close() {
            if (u != null) {
                u.close();
            }
            if (d1 != null) {
                d1.close();
            }
            if (d2 != null) {
                d2.close();
            }
        }
    }

    public record AutogradRuntimeCatalog(
            int exportedSymbolCount,
            int optimizerCount,
            int schedulerCount,
            int maxForwardDualNesting,
            int forwardDualGuardBytes,
            int diffLevelIdBytes) {}

    private static final MethodHandle DUAL_UPCALL_TARGET = resolveDualUpcallTarget();

    private Autograd() {}

    private static MethodHandle resolveDualUpcallTarget() {
        try {
            return MethodHandles.lookup().findStatic(
                    Autograd.class,
                    "dualUpcallTrampoline",
                    MethodType.methodType(
                            int.class,
                            DualFn.class,
                            AtomicReference.class,
                            MemorySegment.class,
                            MemorySegment.class,
                            MemorySegment.class));
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    @SuppressWarnings("restricted")
    private static int dualUpcallTrampoline(
            DualFn fn,
            AtomicReference<Throwable> errorSlot,
            MemorySegment dualInPtr,
            MemorySegment userData,
            MemorySegment outDualPtr) {
        try (DualTensor borrowedIn = DualTensor.borrowed(dualInPtr)) {
            DualTensor result = fn.apply(borrowedIn);
            if (result == null || !result.isValid()) {
                return SynopStatus.ERR_NULL_POINTER.code();
            }
            MemorySegment ownedOut = result.releaseToNative();
            outDualPtr.reinterpret(ValueLayout.ADDRESS.byteSize())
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

    @SuppressWarnings("restricted")
    private static MemorySegment bindDualUpcall(
            Arena arena, DualFn fn, AtomicReference<Throwable> errorSlot) {
        MethodHandle bound = MethodHandles.insertArguments(DUAL_UPCALL_TARGET, 0, fn, errorSlot);
        return SynopNativeLib.linker().upcallStub(bound, NativeAutograd.DUAL_FN_DESC, arena);
    }

    private static <T> SynopResult<T> callbackError(int status, AtomicReference<Throwable> errorSlot) {
        Throwable cbErr = errorSlot.get();
        if (cbErr != null) {
            return SynopResult.err(
                    SynopStatus.fromCode(status),
                    cbErr.getMessage() == null ? cbErr.toString() : cbErr.getMessage());
        }
        return SynopResult.fromNativeError(status);
    }

    // =========================================================================
    // Gradient Clipping & Verification
    // =========================================================================

    public static SynopResult<Float> clipGradNorm(Tensor[] grads, float maxNorm) {
        try (Arena arena = Arena.ofConfined()) {
            long count = grads == null ? 0L : grads.length;
            MemorySegment gArr = TensorBridge.allocateHandleArray(arena, grads);
            MemorySegment outNorm = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_CLIP_GRAD_NORM.invokeExact(
                    gArr, count, maxNorm, outNorm);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNorm.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Float> verifyGrads(Tensor[] grads) {
        try (Arena arena = Arena.ofConfined()) {
            long count = grads == null ? 0L : grads.length;
            MemorySegment gArr = TensorBridge.allocateHandleArray(arena, grads);
            MemorySegment outNorm = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_VERIFY_GRADS.invokeExact(
                    gArr, count, outNorm);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNorm.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Higher-Order Forward-Mode AD (JVP, k-th Derivative, PINN, HVP)
    // =========================================================================

    public static SynopResult<JvpResult> jvp(DualFn func, Tensor primal, Tensor tangent) {
        Objects.requireNonNull(func, "func");
        try (Arena arena = Arena.ofConfined()) {
            AtomicReference<Throwable> errorSlot = new AtomicReference<>();
            MemorySegment stub = bindDualUpcall(arena, func, errorSlot);
            MemorySegment outPrimal = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outTangent = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_JVP.invokeExact(
                    stub,
                    MemorySegment.NULL,
                    TensorBridge.unwrap(primal),
                    TensorBridge.unwrap(tangent),
                    outPrimal,
                    outTangent);
            if (status != SynopStatus.OK.code()) {
                return callbackError(status, errorSlot);
            }
            return SynopResult.ok(new JvpResult(
                    TensorBridge.wrap(outPrimal.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outTangent.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> kthDirectionalDerivative(
            DualFn func, Tensor primal, Tensor direction, long order) {
        Objects.requireNonNull(func, "func");
        try (Arena arena = Arena.ofConfined()) {
            AtomicReference<Throwable> errorSlot = new AtomicReference<>();
            MemorySegment stub = bindDualUpcall(arena, func, errorSlot);
            MemorySegment outDeriv = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_KTH_DIRECTIONAL_DERIVATIVE.invokeExact(
                    stub,
                    MemorySegment.NULL,
                    TensorBridge.unwrap(primal),
                    TensorBridge.unwrap(direction),
                    order,
                    outDeriv);
            if (status != SynopStatus.OK.code()) {
                return callbackError(status, errorSlot);
            }
            return SynopResult.ok(TensorBridge.wrap(outDeriv.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<PinnDerivativesResult> pinnPdeDerivatives(
            DualFn func, Tensor coords, Tensor direction) {
        Objects.requireNonNull(func, "func");
        try (Arena arena = Arena.ofConfined()) {
            AtomicReference<Throwable> errorSlot = new AtomicReference<>();
            MemorySegment stub = bindDualUpcall(arena, func, errorSlot);
            MemorySegment outU = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outD1 = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outD2 = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_PINN_PDE_DERIVATIVES.invokeExact(
                    stub,
                    MemorySegment.NULL,
                    TensorBridge.unwrap(coords),
                    TensorBridge.unwrap(direction),
                    outU,
                    outD1,
                    outD2);
            if (status != SynopStatus.OK.code()) {
                return callbackError(status, errorSlot);
            }
            return SynopResult.ok(new PinnDerivativesResult(
                    TensorBridge.wrap(outU.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outD1.get(ValueLayout.ADDRESS, 0L)),
                    TensorBridge.wrap(outD2.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> hvp(DualFn gradFn, Tensor point, Tensor vector) {
        Objects.requireNonNull(gradFn, "gradFn");
        try (Arena arena = Arena.ofConfined()) {
            AtomicReference<Throwable> errorSlot = new AtomicReference<>();
            MemorySegment stub = bindDualUpcall(arena, gradFn, errorSlot);
            MemorySegment outHv = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_HVP.invokeExact(
                    stub,
                    MemorySegment.NULL,
                    TensorBridge.unwrap(point),
                    TensorBridge.unwrap(vector),
                    outHv);
            if (status != SynopStatus.OK.code()) {
                return callbackError(status, errorSlot);
            }
            return SynopResult.ok(TensorBridge.wrap(outHv.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> hvpQuadratic(
            Tensor hessianMatrix, Tensor point, Tensor vector) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHv = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_HVP_QUADRATIC.invokeExact(
                    TensorBridge.unwrap(hessianMatrix),
                    TensorBridge.unwrap(point),
                    TensorBridge.unwrap(vector),
                    outHv);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(outHv.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Runtime Capability Catalog
    // =========================================================================

    public static SynopResult<AutogradRuntimeCatalog> runtimeCatalog() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(NativeAutograd.AUTOGRAD_RUNTIME_CATALOG_LAYOUT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_RUNTIME_CATALOG.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new AutogradRuntimeCatalog(
                    (int) NativeAutograd.VH_CAT_EXPORTED_SYMBOL_COUNT.get(out, 0L),
                    (int) NativeAutograd.VH_CAT_OPTIMIZER_COUNT.get(out, 0L),
                    (int) NativeAutograd.VH_CAT_SCHEDULER_COUNT.get(out, 0L),
                    (int) NativeAutograd.VH_CAT_MAX_FORWARD_DUAL_NESTING.get(out, 0L),
                    (int) NativeAutograd.VH_CAT_FORWARD_DUAL_GUARD_BYTES.get(out, 0L),
                    (int) NativeAutograd.VH_CAT_DIFF_LEVEL_ID_BYTES.get(out, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
