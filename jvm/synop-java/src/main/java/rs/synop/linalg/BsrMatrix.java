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
 * RAII wrapper over an opaque 8-byte Rust {@code SynopBsrMatrixHandle}.
 */
public final class BsrMatrix implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private BsrMatrix(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<BsrMatrix> create(
            long blockRows,
            long blockCols,
            long blockR,
            long blockC,
            int[] rowPtr,
            int[] colIdx,
            float[] blocks) {
        if (blockRows < 0L || blockCols < 0L || blockR < 0L || blockC < 0L) {
            return SynopResult.err(SynopStatus.ERR_INVALID_ARG, "BSR block dimensions must be non-negative");
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rpSeg = rowPtr == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, rowPtr);
            long rpLen = rowPtr == null ? 1L : rowPtr.length;
            MemorySegment ciSeg = colIdx == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_INT, colIdx);
            long ciLen = colIdx == null ? 1L : colIdx.length;
            MemorySegment blSeg = blocks == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, blocks);
            long blLen = blocks == null ? 1L : blocks.length;
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_BSR_NEW.invokeExact(
                    blockRows, blockCols, blockR, blockC,
                    rpSeg, rpLen, ciSeg, ciLen, blSeg, blLen, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new BsrMatrix(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeTensor.SYNOP_SPARSE_BSR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<SparseShape> shape() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outRows = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outCols = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeTensor.SYNOP_SPARSE_BSR_SHAPE.invokeExact(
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
            int status = (int) NativeTensor.SYNOP_SPARSE_BSR_NNZ.invokeExact(rawHandle(), outNnz);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(outNnz.get(ValueLayout.JAVA_LONG, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Tensor> spmm(Tensor x) {
        MemorySegment xPtr = x == null ? MemorySegment.NULL : x.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_BSR_SPMM.invokeExact(
                    rawHandle(), xPtr, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(NativeTensor.adoptTensorHandle(outHandle.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
