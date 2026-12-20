package rs.synop.dist;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII owner of a native {@code SynopTensorHandle} produced by {@code synop-dist} collectives.
 *
 * <p>Calling {@link #close()} is idempotent and releases the native tensor via
 * {@code synop_tensor_free}.
 */
public final class DistTensor implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    DistTensor(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Returns {@code true} while this handle owns a live native tensor. */
    public boolean isValid() {
        return !handle.get().equals(MemorySegment.NULL);
    }

    /** Returns the underlying native handle pointer, or {@link MemorySegment#NULL} if closed. */
    public MemorySegment rawHandle() {
        return handle.get();
    }

    @Override
    public void close() {
        MemorySegment h = handle.getAndSet(MemorySegment.NULL);
        if (!h.equals(MemorySegment.NULL)) {
            try {
                NativeCore.SYNOP_TENSOR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Long> rank() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outRank = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeCore.SYNOP_TENSOR_RANK.invokeExact(rawHandle(), outRank);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outRank.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> numel() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outNumel = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeCore.SYNOP_TENSOR_NUMEL.invokeExact(rawHandle(), outNumel);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNumel.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<long[]> shape() {
        SynopResult<Long> rankRes = rank();
        if (rankRes.isErr()) {
            return SynopResult.err(rankRes.error());
        }
        long r = rankRes.unwrap();
        if (r > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "tensor rank exceeds int range: " + r);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outDims = arena.allocate(ValueLayout.JAVA_LONG, r);
            MemorySegment outRank = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeCore.SYNOP_TENSOR_SHAPE.invokeExact(
                    rawHandle(), outDims, r, outRank);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outDims.toArray(ValueLayout.JAVA_LONG));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> dtypeTag() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTag = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeCore.SYNOP_TENSOR_DTYPE_TAG.invokeExact(rawHandle(), outTag);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outTag.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<float[]> toF32Array() {
        SynopResult<Long> numelRes = numel();
        if (numelRes.isErr()) {
            return SynopResult.err(numelRes.error());
        }
        long n = numelRes.unwrap();
        if (n > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "tensor numel exceeds int range: " + n);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_FLOAT, n);
            int status = (int) NativeCore.SYNOP_TENSOR_COPY_F32.invokeExact(rawHandle(), outBuf, n);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<double[]> toF64Array() {
        SynopResult<Long> numelRes = numel();
        if (numelRes.isErr()) {
            return SynopResult.err(numelRes.error());
        }
        long n = numelRes.unwrap();
        if (n > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "tensor numel exceeds int range: " + n);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_DOUBLE, n);
            int status = (int) NativeCore.SYNOP_TENSOR_COPY_F64.invokeExact(rawHandle(), outBuf, n);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_DOUBLE));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<long[]> toI64Array() {
        SynopResult<Long> numelRes = numel();
        if (numelRes.isErr()) {
            return SynopResult.err(numelRes.error());
        }
        long n = numelRes.unwrap();
        if (n > Integer.MAX_VALUE) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "tensor numel exceeds int range: " + n);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outBuf = arena.allocate(ValueLayout.JAVA_LONG, n);
            int status = (int) NativeCore.SYNOP_TENSOR_COPY_I64.invokeExact(rawHandle(), outBuf, n);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outBuf.toArray(ValueLayout.JAVA_LONG));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
