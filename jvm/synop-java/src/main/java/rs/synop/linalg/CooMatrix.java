package rs.synop.linalg;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeTensor;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopCooMatrixHandle}.
 */
public final class CooMatrix implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private CooMatrix(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<CooMatrix> create(
            long rows,
            long cols,
            int[] rowIndices,
            int[] colIndices,
            float[] values) {
        if (rows < 0L || cols < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "rows and cols must be non-negative");
        }
        if (rowIndices != null && colIndices != null && values != null
                && (rowIndices.length != colIndices.length || rowIndices.length != values.length)) {
            return SynopResult.err(
                    SynopStatus.ERR_INVALID_ARG,
                    "COO rowIndices, colIndices, and values must have equal length");
        }
        try (Arena arena = Arena.ofConfined()) {
            long nnz = rowIndices != null ? rowIndices.length
                    : (colIndices != null ? colIndices.length : (values != null ? values.length : 1L));
            MemorySegment rowSeg = rowIndices == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, rowIndices);
            MemorySegment colSeg = colIndices == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, colIndices);
            MemorySegment valSeg = values == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, values);
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_COO_NEW.invokeExact(
                    rows, cols, rowSeg, colSeg, valSeg, nnz, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CooMatrix(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeTensor.SYNOP_SPARSE_COO_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<SparseShape> shape() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outRows = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outCols = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeTensor.SYNOP_SPARSE_COO_SHAPE.invokeExact(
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
            int status = (int) NativeTensor.SYNOP_SPARSE_COO_NNZ.invokeExact(rawHandle(), outNnz);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNnz.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<CsrMatrix> toCsr() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_COO_TO_CSR.invokeExact(
                    rawHandle(), outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CsrMatrix(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
