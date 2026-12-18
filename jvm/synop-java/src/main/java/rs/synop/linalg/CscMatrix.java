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
 * RAII wrapper over an opaque 8-byte Rust {@code SynopCscMatrixHandle}.
 */
public final class CscMatrix implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    CscMatrix(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<CscMatrix> fromCsr(CsrMatrix csr) {
        MemorySegment csrPtr = csr == null ? MemorySegment.NULL : csr.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSC_FROM_CSR.invokeExact(
                    csrPtr, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new CscMatrix(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeTensor.SYNOP_SPARSE_CSC_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<SparseShape> shape() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outRows = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outCols = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeTensor.SYNOP_SPARSE_CSC_SHAPE.invokeExact(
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
            int status = (int) NativeTensor.SYNOP_SPARSE_CSC_NNZ.invokeExact(rawHandle(), outNnz);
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
            int status = (int) NativeTensor.SYNOP_SPARSE_CSC_SPMM.invokeExact(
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
