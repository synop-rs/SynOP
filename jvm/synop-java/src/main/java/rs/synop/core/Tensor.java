package rs.synop.core;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.safety.DomainScalars.PositiveF32;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopTensorHandle}.
 *
 * <p>Calling {@link #close()} is idempotent and releases native memory deterministically via
 * {@code synop_tensor_free}. All scratch marshaling buffers use confined {@link Arena}s.
 */
public final class Tensor implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private Tensor(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    static Tensor fromRawHandle(MemorySegment rawHandle) {
        return new Tensor(rawHandle);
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

    // =========================================================================
    // Constructors
    // =========================================================================

    public static SynopResult<Tensor> fromF32(float[] data, long[] dims) {
        return createFromF32(NativeCore.SYNOP_TENSOR_FROM_F32, data, dims);
    }

    public static SynopResult<Tensor> fromF32Finite(float[] data, long[] dims) {
        return createFromF32(NativeCore.SYNOP_TENSOR_FROM_F32_FINITE, data, dims);
    }

    public static SynopResult<Tensor> fromF32MaskSafe(float[] data, long[] dims) {
        return createFromF32(NativeCore.SYNOP_TENSOR_FROM_F32_MASK_SAFE, data, dims);
    }

    public static SynopResult<Tensor> causalMaskF32(long seqLen) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCore.SYNOP_TENSOR_CAUSAL_MASK_F32.invokeExact(seqLen, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> zerosF32(long[] dims) {
        return createFromDimsOnly(NativeCore.SYNOP_TENSOR_ZEROS_F32, dims);
    }

    public static SynopResult<Tensor> onesF32(long[] dims) {
        return createFromDimsOnly(NativeCore.SYNOP_TENSOR_ONES_F32, dims);
    }

    public static SynopResult<Tensor> fromF64(double[] data, long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dataSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_DOUBLE, data);
            long dataLen = data == null ? 1L : data.length;
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 1L : dims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCore.SYNOP_TENSOR_FROM_F64.invokeExact(
                    dataSeg, dataLen, dimsSeg, rank, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public static SynopResult<Tensor> fromI64(long[] data, long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dataSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, data);
            long dataLen = data == null ? 1L : data.length;
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 1L : dims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCore.SYNOP_TENSOR_FROM_I64.invokeExact(
                    dataSeg, dataLen, dimsSeg, rank, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> cloneTensor() {
        return unaryTensorOp(NativeCore.SYNOP_TENSOR_CLONE);
    }

    // =========================================================================
    // Introspection & Host Extraction
    // =========================================================================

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

    // =========================================================================
    // Numeric Verification & Core Ops
    // =========================================================================

    public SynopResult<Void> assertFinite() {
        try {
            int status = (int) NativeCore.SYNOP_TENSOR_ASSERT_FINITE.invokeExact(rawHandle());
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> assertMaskSafe() {
        try {
            int status = (int) NativeCore.SYNOP_TENSOR_ASSERT_MASK_SAFE.invokeExact(rawHandle());
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> add(Tensor other) {
        return binaryTensorOp(NativeCore.SYNOP_TENSOR_ADD, other);
    }

    public SynopResult<Tensor> addFinite(Tensor other) {
        return binaryTensorOp(NativeCore.SYNOP_TENSOR_ADD_FINITE, other);
    }

    public SynopResult<Tensor> sub(Tensor other) {
        return binaryTensorOp(NativeCore.SYNOP_TENSOR_SUB, other);
    }

    public SynopResult<Tensor> mul(Tensor other) {
        return binaryTensorOp(NativeCore.SYNOP_TENSOR_MUL, other);
    }

    public SynopResult<Tensor> matmul(Tensor other) {
        return matmul(other, false);
    }

    public SynopResult<Tensor> matmul(Tensor other, boolean transposeB) {
        MemorySegment rhs = other == null ? MemorySegment.NULL : other.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeCore.SYNOP_TENSOR_MATMUL.invokeExact(
                    rawHandle(), rhs, transposeB, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> softmax() {
        return unaryTensorOp(NativeCore.SYNOP_TENSOR_SOFTMAX);
    }

    public SynopResult<Tensor> softmaxMaskSafe() {
        return unaryTensorOp(NativeCore.SYNOP_TENSOR_SOFTMAX_MASK_SAFE);
    }

    public SynopResult<Tensor> applyAdditiveMask(Tensor mask) {
        return binaryTensorOp(NativeCore.SYNOP_TENSOR_APPLY_ADDITIVE_MASK, mask);
    }

    public SynopResult<Tensor> logSoftmaxMaskSafe() {
        return unaryTensorOp(NativeCore.SYNOP_TENSOR_LOG_SOFTMAX_MASK_SAFE);
    }

    // =========================================================================
    // VerifiedGrads
    // =========================================================================

    public static SynopResult<Float> clipAndVerifyGrads(List<Tensor> grads, PositiveF32 maxNorm) {
        if (grads == null) {
            return clipAndVerifyGrads((Tensor[]) null, maxNorm);
        }
        return clipAndVerifyGrads(grads.toArray(Tensor[]::new), maxNorm);
    }

    public static SynopResult<Float> clipAndVerifyGrads(Tensor[] grads, PositiveF32 maxNorm) {
        if (maxNorm == null) {
            return SynopResult.err(SynopStatus.ERR_NULL_POINTER, "null maxNorm");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment ptrArray;
            long count;
            if (grads == null) {
                ptrArray = MemorySegment.NULL;
                count = 1L;
            } else {
                count = grads.length;
                ptrArray = arena.allocate(ValueLayout.ADDRESS, count);
                for (int i = 0; i < grads.length; i++) {
                    MemorySegment h = grads[i] == null ? MemorySegment.NULL : grads[i].rawHandle();
                    ptrArray.setAtIndex(ValueLayout.ADDRESS, i, h);
                }
            }
            MemorySegment outNorm = arena.allocate(ValueLayout.JAVA_FLOAT);
            int status = (int) NativeCore.SYNOP_CLIP_AND_VERIFY_GRADS.invokeExact(
                    ptrArray, count, maxNorm.value(), outNorm);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNorm.get(ValueLayout.JAVA_FLOAT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    // =========================================================================
    // Internal Helpers
    // =========================================================================

    private static SynopResult<Tensor> createFromF32(
            MethodHandle ctor,
            float[] data,
            long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dataSeg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, data);
            long dataLen = data == null ? 1L : data.length;
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 1L : dims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) ctor.invokeExact(dataSeg, dataLen, dimsSeg, rank, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private static SynopResult<Tensor> createFromDimsOnly(MethodHandle ctor, long[] dims) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimsSeg = dims == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_LONG, dims);
            long rank = dims == null ? 1L : dims.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) ctor.invokeExact(dimsSeg, rank, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<Tensor> unaryTensorOp(MethodHandle op) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) op.invokeExact(rawHandle(), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    private SynopResult<Tensor> binaryTensorOp(MethodHandle op, Tensor other) {
        MemorySegment rhs = other == null ? MemorySegment.NULL : other.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) op.invokeExact(rawHandle(), rhs, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new Tensor(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
