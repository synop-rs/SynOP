package rs.synop.linalg;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.core.Tensor;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeTensor;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopCsrMatrixHandle}.
 */
public final class CsrMatrix implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    CsrMatrix(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    /** Builds a CSR sparse matrix from a 2D dense tensor, pruning entries with {@code |x| <= eps}. */
    public static SynopResult<CsrMatrix> fromDense(Tensor dense, float eps) {
        MemorySegment densePtr = dense == null ? MemorySegment.NULL : dense.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSR_FROM_DENSE.invokeExact(
                    densePtr, eps, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CsrMatrix(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeTensor.SYNOP_SPARSE_CSR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<SparseShape> shape() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outRows = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outCols = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSR_SHAPE.invokeExact(
                    rawHandle(), outRows, outCols);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new SparseShape(
                    outRows.get(ValueLayout.JAVA_LONG, 0L),
                    outCols.get(ValueLayout.JAVA_LONG, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Long> nnz() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outNnz = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSR_NNZ.invokeExact(rawHandle(), outNnz);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNnz.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<CsrMatrix> transpose() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSR_TRANSPOSE.invokeExact(
                    rawHandle(), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CsrMatrix(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<CscMatrix> toCsc() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSR_TO_CSC.invokeExact(
                    rawHandle(), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CscMatrix(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> spmm(Tensor rhs) {
        MemorySegment rhsPtr = rhs == null ? MemorySegment.NULL : rhs.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSR_SPMM.invokeExact(
                    rawHandle(), rhsPtr, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> spmv(Tensor x) {
        MemorySegment xPtr = x == null ? MemorySegment.NULL : x.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSR_SPMV.invokeExact(
                    rawHandle(), xPtr, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<CsrMatrix> sddmm(Tensor lhs, Tensor rhs) {
        MemorySegment lhsPtr = lhs == null ? MemorySegment.NULL : lhs.rawHandle();
        MemorySegment rhsPtr = rhs == null ? MemorySegment.NULL : rhs.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSR_SDDMM.invokeExact(
                    rawHandle(), lhsPtr, rhsPtr, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CsrMatrix(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
