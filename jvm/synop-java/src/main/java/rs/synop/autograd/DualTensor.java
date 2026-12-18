package rs.synop.autograd;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeAutograd;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over {@code SynopDualTensorHandle} for arbitrary-order forward-mode AD.
 *
 * <p>Instances passed into {@link Autograd.DualFn} callbacks are borrowed (non-owning); their
 * {@link #close()} method is a safe no-op.
 */
public final class DualTensor implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;
    private final boolean owned;

    private DualTensor(MemorySegment rawHandle, boolean owned) {
        this.handle = new AtomicReference<>(rawHandle);
        this.owned = owned;
    }

    static DualTensor owned(MemorySegment rawHandle) {
        return new DualTensor(rawHandle, true);
    }

    static DualTensor borrowed(MemorySegment rawHandle) {
        return new DualTensor(rawHandle, false);
    }

    public static SynopResult<DualTensor> constant(Tensor primal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_CONSTANT.invokeExact(
                    TensorBridge.unwrap(primal), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<DualTensor> create(Tensor primal, Tensor tangent, int level) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_NEW.invokeExact(
                    TensorBridge.unwrap(primal), TensorBridge.unwrap(tangent), level, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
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

    /** Transfers an owned Rust {@code SynopDualTensorHandle*} to a native callback out-slot. */
    MemorySegment releaseToNative() {
        if (owned) {
            return handle.getAndSet(MemorySegment.NULL);
        }
        // Borrowed dual returned verbatim (e.g., identity f(x) = x): materialize a fresh owned copy.
        DualTensor copy = scale(1.0f).unwrap();
        return copy.handle.getAndSet(MemorySegment.NULL);
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (owned && !h.equals(MemorySegment.NULL)) {
            try {
                NativeAutograd.SYNOP_AUTOGRAD_DUAL_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    private static MemorySegment ptr(DualTensor d) {
        return d == null ? MemorySegment.NULL : d.rawHandle();
    }

    private SynopResult<DualTensor> unary(MethodHandle mh) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) mh.invokeExact(rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<DualTensor> binary(MethodHandle mh, DualTensor rhs) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) mh.invokeExact(rawHandle(), ptr(rhs), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> nestingOrder() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_NESTING_ORDER.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> primal() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_PRIMAL.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(TensorBridge.wrap(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Optional<Tensor>> tangent(int level) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTangent = arena.allocate(ValueLayout.ADDRESS);
            MemorySegment outFound = arena.allocate(ValueLayout.JAVA_BOOLEAN);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_TANGENT.invokeExact(
                    rawHandle(), level, outTangent, outFound);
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

    public SynopResult<DualTensor> add(DualTensor rhs) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_ADD, rhs);
    }

    public SynopResult<DualTensor> sub(DualTensor rhs) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_SUB, rhs);
    }

    public SynopResult<DualTensor> mul(DualTensor rhs) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_MUL, rhs);
    }

    public SynopResult<DualTensor> div(DualTensor rhs) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_DIV, rhs);
    }

    public SynopResult<DualTensor> matmul(DualTensor rhs) {
        return binary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_MATMUL, rhs);
    }

    public SynopResult<DualTensor> scale(float s) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_SCALE.invokeExact(
                    rawHandle(), s, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DualTensor> addScalar(float c) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_ADD_SCALAR.invokeExact(
                    rawHandle(), c, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DualTensor> recip() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_RECIP);
    }

    public SynopResult<DualTensor> sin() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_SIN);
    }

    public SynopResult<DualTensor> cos() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_COS);
    }

    public SynopResult<DualTensor> exp() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_EXP);
    }

    public SynopResult<DualTensor> log() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_LOG);
    }

    public SynopResult<DualTensor> sqrt() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_SQRT);
    }

    public SynopResult<DualTensor> tanh() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_TANH);
    }

    public SynopResult<DualTensor> sigmoid() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_SIGMOID);
    }

    public SynopResult<DualTensor> silu() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_SILU);
    }

    public SynopResult<DualTensor> gelu() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_GELU);
    }

    public SynopResult<DualTensor> relu() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_RELU);
    }

    public SynopResult<DualTensor> softmaxLast() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_SOFTMAX_LAST);
    }

    public SynopResult<DualTensor> sumAxis(long dim, boolean keepdim) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_SUM_AXIS.invokeExact(
                    rawHandle(), dim, keepdim, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DualTensor> reshape(long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            long rank = dims == null ? 0L : dims.length;
            MemorySegment dimsSeg = rank == 0L
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_RESHAPE.invokeExact(
                    rawHandle(), dimsSeg, rank, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DualTensor> transpose(long dim0, long dim1) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_TRANSPOSE.invokeExact(
                    rawHandle(), dim0, dim1, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DualTensor> powU32(int expVal) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeAutograd.SYNOP_AUTOGRAD_DUAL_POW_U32.invokeExact(
                    rawHandle(), expVal, out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(owned(out.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<DualTensor> sumAll() {
        return unary(NativeAutograd.SYNOP_AUTOGRAD_DUAL_SUM_ALL);
    }
}
