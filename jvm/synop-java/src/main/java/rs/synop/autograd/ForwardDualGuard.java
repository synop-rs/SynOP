package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII scope guard over {@code SynopForwardDualGuardHandle} preventing perturbation confusion
 * across nested forward-mode AD levels.
 */
public final class ForwardDualGuard implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private ForwardDualGuard(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static int maxDepth() {
        try {
            return (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_MAX_DEPTH.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static int currentLevel() {
        try {
            return (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_CURRENT_LEVEL.invokeExact();
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<ForwardDualGuard> enter() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_ENTER.invokeExact(out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new ForwardDualGuard(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Integer> verifyNestedEnter(long depth) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_VERIFY_NESTED_ENTER.invokeExact(
                    depth, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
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
                NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> level() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_LEVEL.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> parentLevel() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_PARENT_LEVEL.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> nestingDepth() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_NESTING_DEPTH.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DualTensor> makeDual(Tensor primal, Tensor tangent) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_MAKE_DUAL.invokeExact(
                    rawHandle(), TensorBridge.unwrap(primal), TensorBridge.unwrap(tangent), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(DualTensor.owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Optional<Tensor>> unpackTangent(DualTensor dual) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTangent = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            MemorySegment dPtr = dual == null ? MemorySegment.NULL : dual.rawHandle();
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_FORWARD_DUAL_GUARD_UNPACK_TANGENT.invokeExact(
                    rawHandle(), dPtr, outTangent, outFound);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            if (!outFound.get(ValueLayout.JAVA_BOOLEAN, 0L)) {
                return SynopResult.ok(Optional.empty());
            }
            return SynopResult.ok(Optional.ofNullable(TensorBridge.wrap(outTangent.get(ValueLayout.ADDRESS, 0L))));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
