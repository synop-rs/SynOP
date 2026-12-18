package rs.synop.graph;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.concurrent.atomic.AtomicReference;
import rs.synop.nativeabi.NativeCore;
import rs.synop.nativeabi.NativeGraph;
import rs.synop.safety.SynopResult;
import rs.synop.safety.SynopStatus;

/**
 * RAII wrapper over an opaque 8-byte Rust {@code SynopGraphExecutorHandle}.
 */
public final class GraphExecutor implements AutoCloseable {
    private final AtomicReference<MemorySegment> handle;

    private GraphExecutor(MemorySegment rawHandle) {
        this.handle = new AtomicReference<>(rawHandle);
    }

    public static SynopResult<GraphExecutor> compile(IrGraph graph, boolean optimize, boolean jit) {
        MemorySegment graphHandle = graph == null ? MemorySegment.NULL : graph.rawHandle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outHandle = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_GRAPH_EXECUTOR_COMPILE.invokeExact(
                    graphHandle, optimize, jit, outHandle);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GraphExecutor(outHandle.get(ValueLayout.ADDRESS, 0L)));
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
                NativeGraph.SYNOP_GRAPH_EXECUTOR_FREE.invokeExact(h);
            } catch (Throwable t) {
                throw NativeCore.wrapThrowable(t);
            }
        }
    }

    public SynopResult<Integer> liveKernelCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_EXECUTOR_LIVE_KERNEL_COUNT.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Integer> jitKernelCount() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) NativeGraph.SYNOP_GRAPH_EXECUTOR_JIT_KERNEL_COUNT.invokeExact(
                    rawHandle(), out);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(out.get(ValueLayout.JAVA_INT, 0L));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> setInputF32(int slot, float[] data) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = data == null
                    ? MemorySegment.NULL
                    : arena.allocateFrom(ValueLayout.JAVA_FLOAT, data);
            long len = data == null ? 0L : data.length;
            int status = (int) NativeGraph.SYNOP_GRAPH_EXECUTOR_SET_INPUT_F32.invokeExact(
                    rawHandle(), slot, seg, len);
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    public SynopResult<Void> execute() {
        try {
            int status = (int) NativeGraph.SYNOP_GRAPH_EXECUTOR_EXECUTE.invokeExact(rawHandle());
            return status == SynopStatus.OK.code()
                    ? SynopResult.ok(null)
                    : SynopResult.fromNativeError(status);
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Reads output {@code outIdx} as an F32 array using two-phase sizing. */
    public SynopResult<float[]> readOutputF32(int outIdx) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outLen = arena.allocate(ValueLayout.JAVA_LONG);
            int status = (int) NativeGraph.SYNOP_GRAPH_EXECUTOR_READ_OUTPUT_F32.invokeExact(
                    rawHandle(), outIdx, MemorySegment.NULL, 0L, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            long len = outLen.get(ValueLayout.JAVA_LONG, 0L);
            if (len == 0L) {
                return SynopResult.ok(new float[0]);
            }
            MemorySegment buf = arena.allocate(ValueLayout.JAVA_FLOAT, len);
            status = (int) NativeGraph.SYNOP_GRAPH_EXECUTOR_READ_OUTPUT_F32.invokeExact(
                    rawHandle(), outIdx, buf, len, outLen);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(buf.toArray(ValueLayout.JAVA_FLOAT));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }

    /** Clones output {@code outIdx} into a newly owned {@link GraphTensor}. */
    public SynopResult<GraphTensor> outputTensor(int outIdx) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment outTensor = arena.allocate(ValueLayout.ADDRESS);
            int status = (int) NativeGraph.SYNOP_GRAPH_EXECUTOR_OUTPUT_TENSOR.invokeExact(
                    rawHandle(), outIdx, outTensor);
            if (status != SynopStatus.OK.code()) {
                return SynopResult.fromNativeError(status);
            }
            return SynopResult.ok(new GraphTensor(outTensor.get(ValueLayout.ADDRESS, 0L)));
        } catch (Throwable t) {
            throw NativeCore.wrapThrowable(t);
        }
    }
}
